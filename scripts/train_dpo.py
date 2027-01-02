"""DPO on (good, bad) answer pairs, or its control: plain SFT on only the good answers.

Usage (from the repo root, after scripts/make_pairs.py; letters models only):
    python scripts/train_dpo.py --out-dir checkpoints/dpo
    python scripts/train_dpo.py --loss sft --out-dir checkpoints/dpo_control

Both use the same pairs, steps and learning rate. The only difference is the loss, so the
control shows what the bad answers add.

The base model's logprobs are worked out once, before training, and saved next to the pairs.
So no second model is needed, and another run on the same pairs can skip that step.

Every --eval-every steps, on data that is not trained on:
    solved     greedy solve rate on val cubes. The best checkpoint is picked with this
    loss       DPO loss on held-out pairs. Must be 0.693 (ln 2) at step 0
    prefers    share of pairs where the good answer gained on the bad one since step 0
    good, bad  how much the logprob of the good / bad answers changed since step 0. Both
               falling a lot is a known DPO problem: the model moves to other answers

Outputs in --out-dir: config.json, log.jsonl, best/ and last/
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from papercube.bfs import DistanceTable
from papercube.data import load_states
from papercube.dpo import answer_logprobs, dpo_loss, split_pairs
from papercube.evaluate import format_table
from papercube.sft import collate, completion_loss, decode_moves, tokenize_example
from train_sft import Logger, save_checkpoint, solve_eval  # same folder
from zero_shot import sample_per_depth  # same folder

NOTATION = "letters"


class PairDataset(Dataset):
    """Item i = (tokenised good answer, tokenised bad answer, base logprob of each)."""

    def __init__(self, pairs, base, idx, tok):
        self.pairs, self.base, self.idx, self.tok = pairs, base, idx, tok

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        i = self.idx[i]
        state = tuple(int(x) for x in self.pairs["states"][i])
        good, bad = (tokenize_example(self.tok, state, decode_moves(self.pairs[k][i]), NOTATION) for k in ("good", "bad"))
        return good, bad, self.base["good"][i], self.base["bad"][i]


def collate_pairs(items, pad_id: int) -> dict:
    """Good answers in the first half of the batch, bad answers in the second half."""
    good, bad, base_good, base_bad = zip(*items)
    return {
        "answers": collate([*good, *bad], pad_id),
        "good_only": collate(list(good), pad_id),
        "base_good": torch.tensor(np.array(base_good), dtype=torch.float32),
        "base_bad": torch.tensor(np.array(base_bad), dtype=torch.float32),
    }


def to_device(batch: dict, device) -> dict:
    return {k: to_device(v, device) if isinstance(v, dict) else v.to(device) for k, v in batch.items()}


def policy_logprobs(model, batch):
    """(good, bad): the summed logprob of every answer, under the model being trained."""
    return answer_logprobs(model, batch["answers"]).sum(dim=1).chunk(2)


@torch.no_grad()
def base_logprobs(model, tok, pairs, batch_size, device, autocast, cache: Path, model_name: str) -> dict:
    """Summed logprob of every good and bad answer under the model we start from."""
    key = hashlib.sha256(pairs["states"].tobytes() + pairs["good"].tobytes() + pairs["bad"].tobytes())
    key = f"{model_name} {key.hexdigest()}"
    if cache.exists():
        with np.load(cache) as f:
            if str(f["key"]) == key:
                print(f"Base logprobs loaded from {cache}")
                return {"good": f["good"], "bad": f["bad"]}
    n = len(pairs["cube"])
    empty = {"good": np.zeros(n), "bad": np.zeros(n)}
    loader = DataLoader(PairDataset(pairs, empty, np.arange(n), tok), batch_size=batch_size, num_workers=4,
                        collate_fn=lambda b: collate_pairs(b, tok.pad_token_id))
    model.eval()
    start, good, bad = time.time(), [], []
    for i, batch in enumerate(loader):
        with autocast():
            g, b = policy_logprobs(model, to_device(batch, device))
        good.append(g.float().cpu().numpy())
        bad.append(b.float().cpu().numpy())
        if (i + 1) % 200 == 0:
            print(f"  base logprobs {(i + 1) * batch_size}/{n} ({time.time() - start:.0f}s)", flush=True)
    model.train()
    out = {"good": np.concatenate(good), "bad": np.concatenate(bad)}
    np.savez(cache, key=key, **out)
    return out


@torch.no_grad()
def pair_eval(model, loader, beta, device, autocast) -> dict:
    model.eval()
    rows = []
    for batch in loader:
        batch = to_device(batch, device)
        with autocast():
            good, bad = policy_logprobs(model, batch)
        rows.append(torch.stack([good.float(), bad.float(), batch["base_good"], batch["base_bad"]]))
    model.train()
    good, bad, base_good, base_bad = torch.cat(rows, dim=1)
    return {
        "loss": dpo_loss(good, bad, base_good, base_bad, beta).item(),
        "prefers": ((good - base_good) > (bad - base_bad)).float().mean().item(),
        "good": (good - base_good).mean().item(),
        "bad": (bad - base_bad).mean().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="checkpoints/sft_letters_mix/step_009389", help="the SFT model to start from")
    parser.add_argument("--loss", choices=("dpo", "sft"), default="dpo", help="sft = control, good answers only")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--pairs", default="pairs", help="file name inside data/dpo")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/dpo"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=8, help="pairs per micro-batch (= twice as many answers)")
    parser.add_argument("--grad-accum", type=int, default=4, help="pairs per step = batch-size x grad-accum")
    parser.add_argument("--n-val-pairs", type=int, default=1000)
    parser.add_argument("--min-pairs", type=int, default=5000, help="stop if there are fewer, something went wrong")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--eval-per-depth", type=int, default=300, help="val cubes per depth for the solve rate")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.notation = NOTATION  # solve_eval reads it

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    (args.out_dir / "log.jsonl").unlink(missing_ok=True)  # don't mix with an earlier run
    log = Logger(args.out_dir / "log.jsonl")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = lambda: torch.autocast(device_type=device, dtype=torch.bfloat16)  # noqa: E731

    # --- data and model ------------------------------------------------------------------
    with np.load(args.data_dir / "dpo" / f"{args.pairs}.npz") as f:
        pairs = {k: f[k] for k in f.files}
    if len(pairs["cube"]) < args.min_pairs:
        raise SystemExit(f"only {len(pairs['cube'])} pairs, expected at least {args.min_pairs}")
    tok = AutoTokenizer.from_pretrained(args.model)
    gen_tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    # fp32 weights with bf16 autocast, as in train_sft.py
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, use_kernels=False).to(device)
    model.train()

    base = base_logprobs(model, tok, pairs, args.eval_batch_size // 2, device, autocast,
                         args.data_dir / "dpo" / f"{args.pairs}_base.npz", args.model)
    train_idx, val_idx = split_pairs(pairs["cube"], args.n_val_pairs, np.random.default_rng(args.seed))
    print(f"{len(train_idx)} pairs to train on, {len(val_idx)} held out")

    def loader(idx, batch_size, **kwargs):
        return DataLoader(PairDataset(pairs, base, idx, tok), batch_size=batch_size,
                          collate_fn=lambda b: collate_pairs(b, tok.pad_token_id), **kwargs)

    train_loader = loader(train_idx, args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers,
                          persistent_workers=args.num_workers > 0)
    val_loader = loader(val_idx, args.eval_batch_size // 2)
    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    val_states, val_dists = load_states(args.data_dir / "splits" / "val.npz")
    cubes = sample_per_depth(val_states, val_dists, args.eval_per_depth, args.seed)

    # --- evaluation ----------------------------------------------------------------------
    best = {"solved": -1.0, "step": None}

    def evaluate(step: int) -> None:
        p = pair_eval(model, val_loader, args.beta, device, autocast)
        summary, _ = solve_eval(model, gen_tok, table, cubes, args, device, autocast)
        solved = summary["all"]["solve_rate"]
        log(event="eval", step=step, solved=solved, pairs=p, summary=summary)
        print(f"\n[eval step {step}] solved {100 * solved:.1f}% of {len(cubes)} val cubes  |  held-out pairs: "
              f"loss {p['loss']:.4f}  prefers {100 * p['prefers']:.0f}%  good {p['good']:+.2f}  bad {p['bad']:+.2f}")
        print(format_table(summary), "\n", flush=True)
        if step == 0:
            if abs(p["loss"] - math.log(2)) > 0.01:
                raise SystemExit(f"the DPO loss starts at {p['loss']:.4f} instead of 0.6931, something is wrong")
        elif solved >= best["solved"]:
            best.update(solved=solved, step=step)
            save_checkpoint(model, tok, args.out_dir / "best")

    # --- training ------------------------------------------------------------------------
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = len(train_loader) // args.grad_accum * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(args.warmup_ratio * total_steps), total_steps)
    print(f"{args.loss}: {total_steps} steps of {args.batch_size * args.grad_accum} pairs")

    evaluate(0)
    step, start = 0, time.time()
    for _ in range(args.epochs):
        optimizer.zero_grad()
        losses = []
        for i, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            with autocast():
                if args.loss == "dpo":
                    good, bad = policy_logprobs(model, batch)
                    loss = dpo_loss(good, bad, batch["base_good"], batch["base_bad"], args.beta)
                else:
                    loss = completion_loss(model, batch["good_only"])
            (loss / args.grad_accum).backward()
            losses.append(loss.item())
            if (i + 1) % args.grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            if step % args.log_every == 0:
                mean_loss, losses = sum(losses) / len(losses), []
                left = (time.time() - start) / step * (total_steps - step) / 60
                print(f"step {step}/{total_steps}  loss {mean_loss:.4f}  grad norm {grad_norm:.2f}  ~{left:.0f}m left",
                      flush=True)
                log(event="train", step=step, loss=mean_loss, grad_norm=grad_norm, lr=scheduler.get_last_lr()[0])
            if step % args.eval_every == 0 or step == total_steps:
                evaluate(step)

    save_checkpoint(model, tok, args.out_dir / "last")
    print(f"Done in {(time.time() - start) / 60:.1f}m. Best: step {best['step']}, "
          f"{100 * best['solved']:.1f}% of val cubes solved")


if __name__ == "__main__":
    main()
