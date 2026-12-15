"""Zero-shot baseline: run a model on test states and report metrics per depth.

Usage (from the repo root, after scripts/make_splits.py):
    python scripts/zero_shot.py --n-per-depth 2            # quick smoke test first
    python scripts/zero_shot.py --n-per-depth 50
    python scripts/zero_shot.py --model Qwen/Qwen3-1.7B --n-per-depth 50

Outputs (in results/, which git ignores):
    zero_shot_<model>.jsonl         one line per state: state, depth, raw output, score
    zero_shot_<model>_summary.json  per-depth metrics
Needs torch + transformers (pip install -e ".[train]").
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from papercube.bfs import DistanceTable
from papercube.data import load_states
from papercube.evaluate import format_table, score, summarize
from papercube.prompt import build_prompt, parse_moves


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sample_per_depth(states, distances, n_per_depth, seed):
    by_depth = {}
    for s, d in zip(states, distances):
        by_depth.setdefault(d, []).append(s)
    rng = random.Random(seed)
    picked = []
    for d in sorted(by_depth):
        pool = by_depth[d]
        picked.extend(rng.sample(pool, min(n_per_depth, len(pool))))
    return picked


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch_size, device):
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        outputs.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
        print(f"  {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-per-depth", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    states, distances = load_states(args.data_dir / "splits" / "test.npz")
    picked = sample_per_depth(states, distances, args.n_per_depth, args.seed)
    print(f"{len(picked)} test states ({args.n_per_depth} per depth)")

    device = pick_device()
    print(f"Loading {args.model} on {device}...")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    # bf16 on GPUs that support it (A100, L4), fp16 on older ones (Colab's T4),
    # fp32 elsewhere (Apple MPS / CPU).
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    model.eval()

    prompts = [build_prompt(tok, s) for s in picked]
    start = time.time()
    raw = generate(model, tok, prompts, args.max_new_tokens, args.batch_size, device)
    print(f"Generated in {time.time() - start:.0f}s")

    records = []
    for state, text in zip(picked, raw):
        r = score(table, state, parse_moves(text))
        records.append({"state": list(state), "output": text, **r})

    summary = summarize(records)
    print("\n" + format_table(summary))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.model.split("/")[-1]
    with open(args.out_dir / f"zero_shot_{name}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    config = {k: str(v) for k, v in vars(args).items()}
    (args.out_dir / f"zero_shot_{name}_summary.json").write_text(
        json.dumps({"config": config, "summary": summary}, indent=2)
    )
    print(f"\nSaved to {args.out_dir}/zero_shot_{name}*.json*")
    print("\nA few raw outputs:")
    for r in records[:: max(1, len(records) // 5)][:5]:
        print(f"  depth {r['depth']}: {r['output']!r}")


if __name__ == "__main__":
    main()
