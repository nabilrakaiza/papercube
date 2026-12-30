"""SFT: full fine-tune on optimal solutions, loss on the answer tokens only.

Usage (from the repo root, after scripts/make_sft_data.py):
    # Colab T4 smoke test (fp16, small batches)
    python scripts/train_sft.py --n-train 5000 --batch-size 4 --grad-accum 4 \
        --eval-every 50 --eval-per-depth 10 --grad-checkpointing --out-dir checkpoints/sft_smoke
    # Full run (A100)
    python scripts/train_sft.py --out-dir checkpoints/sft_det_500k
    # Same run, but every move is one letter (= one token)
    python scripts/train_sft.py --notation letters --out-dir checkpoints/sft_letters_500k

Every --eval-every optimizer steps: validation loss, plus greedy decoding on val states
scored with the same harness as the baselines. Checkpoints (bf16 weights + tokenizer) are
saved at the fractions of training given by --save-at, for probing later.

Outputs in --out-dir:
    config.json        arguments
    log.jsonl          one line per log/eval event
    step_XXXXXX/       checkpoints
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from papercube.bfs import DistanceTable
from papercube.evaluate import format_table, score, summarize
from papercube.prompt import NOTATIONS, build_prompt, parse_moves
from papercube.sft import collate, completion_loss, decode_moves, load_sft, tokenize_example
from zero_shot import generate, sample_per_depth  # same folder

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class SFTDataset(Dataset):
    """Tokenises on the fly (in DataLoader workers)."""

    def __init__(self, data: dict[str, np.ndarray], tok, notation: str):
        self.states, self.moves, self.tok = data["states"], data["moves"], tok
        self.notation = notation

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, i):
        state = tuple(int(x) for x in self.states[i])
        return tokenize_example(self.tok, state, decode_moves(self.moves[i]), self.notation)


def subset(data: dict[str, np.ndarray], n: int | None) -> dict[str, np.ndarray]:
    return data if n is None else {k: v[:n] for k, v in data.items()}


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a")

    def __call__(self, **row) -> None:
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()


@torch.no_grad()
def val_loss(model, loader, device, autocast) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast():
            total += completion_loss(model, batch).item()
        n += 1
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def solve_eval(model, gen_tok, table, states, args, device, autocast) -> dict:
    model.eval()
    prompts = [build_prompt(gen_tok, s, args.notation) for s in states]
    with autocast():
        raw = generate(model, gen_tok, prompts, args.max_new_tokens, args.eval_batch_size, device)
    model.train()
    records = [score(table, s, parse_moves(t, args.notation)) for s, t in zip(states, raw)]
    return summarize(records), raw


def save_checkpoint(model, tok, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    if model.config.tie_word_embeddings:  # lm_head shares the embedding matrix
        state_dict.pop("lm_head.weight", None)
    model.save_pretrained(path, state_dict=state_dict)
    tok.save_pretrained(path)
    print(f"  saved {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sft-name", default="sft", help="folder in the data dir with train.npz and val.npz")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--notation", choices=NOTATIONS, default="standard",
                        help="how moves are spelled: R U' F2 (standard) or one letter each (letters)")
    parser.add_argument("--n-train", type=int, default=None, help="use only the first N (default: all)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=16, help="micro-batch per step")
    parser.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch-size x grad-accum")
    parser.add_argument("--grad-checkpointing", action="store_true", help="less memory, ~30%% slower")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-per-depth", type=int, default=100, help="val states per depth for solve eval")
    parser.add_argument("--n-val-loss", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--save-at", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    log = Logger(args.out_dir / "log.jsonl")

    # --- device & precision -----------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # including_emulation=False: a T4 can only emulate bf16, which is slow, so use fp16
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    else:
        amp_dtype = torch.bfloat16
    autocast = lambda: torch.autocast(device_type=device, dtype=amp_dtype)  # noqa: E731
    print(f"Device {device}, autocast {amp_dtype}")

    # --- data ----------------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(args.model)
    gen_tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    train_data = subset(load_sft(args.data_dir / args.sft_name / "train.npz"), args.n_train)
    val = load_sft(args.data_dir / args.sft_name / "val.npz")
    print(f"{len(train_data['states'])} training examples")

    pad = lambda b: collate(b, tok.pad_token_id)  # noqa: E731
    train_loader = DataLoader(
        SFTDataset(train_data, tok, args.notation), batch_size=args.batch_size, shuffle=True, collate_fn=pad,
        num_workers=args.num_workers, drop_last=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        SFTDataset(subset(val, args.n_val_loss), tok, args.notation), batch_size=args.eval_batch_size,
        collate_fn=pad, num_workers=0,
    )
    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    val_tuples = [tuple(int(x) for x in row) for row in val["states"]]
    eval_states = sample_per_depth(val_tuples, [int(d) for d in val["distances"]], args.eval_per_depth, args.seed)
    print(f"Solve eval on {len(eval_states)} val states")

    # --- model ---------------------------------------------------------------------------
    # Weights stay fp32 (AdamW needs full-precision weights); the forward/backward pass
    # runs under autocast in amp_dtype.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, use_kernels=False).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()

    def evaluate(step: int) -> None:
        """Validation loss + solve rate on val states; printed and logged."""
        t = time.time()
        vl = val_loss(model, val_loader, device, autocast)
        summary, raw = solve_eval(model, gen_tok, table, eval_states, args, device, autocast)
        log(event="eval", step=step, val_loss=vl, summary=summary)
        print(f"\n[eval step {step}] val_loss {vl:.4f} ({time.time() - t:.0f}s)")
        print(format_table(summary))
        print("  e.g.", repr(raw[len(raw) // 2]), "\n", flush=True)

    def save(step: int) -> None:
        save_checkpoint(model, tok, args.out_dir / f"step_{step:06d}")

    start = time.time()
    train(model, train_loader, args, device, amp_dtype, evaluate, save, log)
    print(f"Done in {(time.time() - start) / 60:.1f}m")


def train(model, train_loader, args, device, amp_dtype, evaluate, save, log) -> None:
    """The training loop.

    One optimizer step uses args.grad_accum micro-batches, so the effective batch size is
    args.batch_size * args.grad_accum. The learning rate warms up linearly, then follows a
    cosine down to 0. evaluate, save and log are callbacks built in main().
    """
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = round(args.warmup_ratio * total_steps)
    save_steps = {max(1, round(frac * total_steps)) for frac in args.save_at}

    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # fp16 (T4) can round tiny gradients to 0, so the loss is scaled up before backward
    # and the gradients scaled back down before the update. Does nothing for bf16 (A100).
    scaler = torch.amp.GradScaler(device, enabled=amp_dtype == torch.float16)

    step = 0
    evaluate(0)
    start = time.time()
    for epoch in range(args.epochs):
        optimizer.zero_grad()  # drop leftovers if the last epoch ended mid-group
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=amp_dtype):
                loss = completion_loss(model, batch)

            # backward() adds to the existing gradients, so divide to get the average
            scaler.scale(loss / args.grad_accum).backward()

            if (i + 1) % args.grad_accum != 0:
                continue  # group not complete yet, keep accumulating

            scaler.unscale_(optimizer)  # back to real gradient sizes before clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)  # update the weights
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()  # clear the gradients
            step += 1

            if step % args.log_every == 0:
                lr = scheduler.get_last_lr()[0]
                mins_left = (time.time() - start) / step * (total_steps - step) / 60
                print(f"step {step}/{total_steps}  loss {loss.item():.4f}  lr {lr:.1e}  "
                      f"~{mins_left:.0f}m left", flush=True)
                log(event="train", step=step, loss=loss.item(), lr=lr, grad_norm=grad_norm.item())

            if step % args.eval_every == 0 or step == total_steps:
                evaluate(step)

            if step in save_steps:
                save(step)


if __name__ == "__main__":
    main()
