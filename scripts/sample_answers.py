"""Let a trained model write many random answers per d2 cube, for DPO pairs.

Usage (from the repo root, on a GPU; letters models only):
    python scripts/sample_answers.py --model checkpoints/sft_letters_mix/step_009389
    python scripts/sample_answers.py --model ... --cubes 5:50 6:50 --name smoke    # quick check

The work is saved in parts of --part-size cubes. If the job gets killed, run the same
command again: finished parts are skipped.

Output: data/dpo/<name>/part_XXXX.npz, and config.json with the settings.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from papercube.bfs import DistanceTable
from papercube.dpo import MAX_STORED, SOLVED_IT, UNUSABLE, answer_status, encode_answer, pick_cubes
from papercube.evaluate import score
from papercube.prompt import build_prompt, completion_text, parse_moves

NOTATION = "letters"


@torch.no_grad()
def sample(model, tok, cubes, n_samples, max_new_tokens, device) -> list[list[list[int]]]:
    """n_samples answers per cube, as token ids up to and including the end token."""
    enc = tok([build_prompt(tok, s, NOTATION) for s in cubes], return_tensors="pt", padding=True,
              add_special_tokens=False).to(device)
    # Set every sampling option: the model's own defaults are sharper than plain sampling.
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0,
                         top_k=0, num_return_sequences=n_samples, pad_token_id=tok.pad_token_id)
    rows = []
    for ids in out[:, enc["input_ids"].shape[1] :].tolist():
        rows.append(ids[: ids.index(tok.eos_token_id) + 1] if tok.eos_token_id in ids else ids)
    return [rows[i : i + n_samples] for i in range(0, len(rows), n_samples)]


def judge(table, tok, cube, ids: list[int]) -> tuple[np.ndarray, int]:
    """(moves, status) of one answer."""
    moves = parse_moves(tok.decode(ids, skip_special_tokens=True), NOTATION)
    status = answer_status(score(table, cube, moves))
    if status == UNUSABLE:
        return encode_answer([]), UNUSABLE
    # Training rebuilds the tokens from the moves. Skip the odd answer where that would give
    # different tokens from the ones the model wrote (extra spaces, text after the tag).
    if tok(completion_text(moves, NOTATION) + tok.eos_token, add_special_tokens=False)["input_ids"] != ids:
        return encode_answer([]), UNUSABLE
    return encode_answer(moves), status


def parse_counts(items: list[str]) -> dict[int, int | None]:
    pairs = (item.split(":") for item in items)
    return {int(d): None if n == "all" else int(n) for d, n in pairs}


def check_config(path: Path, config: dict) -> None:
    """Refuse to mix parts that were made with different settings."""
    if path.exists():
        old = json.loads(path.read_text())
        if old != config:
            raise SystemExit(f"{path} has different settings:\n{old}\nUse another --name.")
    path.write_text(json.dumps(config, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--name", default="samples", help="output folder inside data/dpo")
    parser.add_argument("--cubes", nargs="+", metavar="DEPTH:N", default=["4:all", "5:all", "6:all", "7:20000", "8:20000"])
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16, help="cubes at once (answers = this x n-samples)")
    parser.add_argument("--part-size", type=int, default=1000)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.data_dir / "dpo" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    check_config(out_dir / "config.json", {k: v for k, v in vars(args).items() if k not in ("data_dir", "name")})

    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    with np.load(args.data_dir / "splits" / "d2.npz") as f:
        states, distances = f["states"], f["distances"]
    idx = pick_cubes(distances, parse_counts(args.cubes), np.random.default_rng(args.seed))
    states, distances = states[idx], distances[idx]
    n_parts = -(-len(idx) // args.part_size)
    print(f"{len(idx)} cubes x {args.n_samples} answers, in {n_parts} parts", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device).eval()

    start, n_done = time.time(), 0
    for part in range(n_parts):
        path = out_dir / f"part_{part:04d}.npz"
        if path.exists():
            continue
        torch.manual_seed(args.seed * 100_000 + part)  # so a part is the same after a restart
        here = slice(part * args.part_size, (part + 1) * args.part_size)
        cubes = [tuple(int(x) for x in row) for row in states[here]]
        moves = np.full((len(cubes), args.n_samples, MAX_STORED), -1, dtype=np.int8)
        status = np.zeros((len(cubes), args.n_samples), dtype=np.uint8)
        for i in range(0, len(cubes), args.batch_size):
            chunk = cubes[i : i + args.batch_size]
            for j, answers in enumerate(sample(model, tok, chunk, args.n_samples, args.max_new_tokens, device)):
                for k, ids in enumerate(answers):
                    moves[i + j, k], status[i + j, k] = judge(table, tok, chunk[j], ids)

        # Write to a temporary name first, so a killed job can't leave half a file behind.
        tmp = out_dir / f"tmp_{part:04d}.npz"
        np.savez_compressed(tmp, states=states[here], distances=distances[here], moves=moves, status=status)
        os.replace(tmp, path)

        n_done += len(cubes)
        left = len(idx) - min(len(idx), (part + 1) * args.part_size)
        print(f"part {part + 1}/{n_parts}  solved {100 * (status == SOLVED_IT).mean():.1f}%  "
              f"unusable {100 * (status == UNUSABLE).mean():.1f}%  "
              f"~{(time.time() - start) / n_done * left / 60:.0f}m left", flush=True)
    print(f"Saved to {out_dir}/")


if __name__ == "__main__":
    main()
