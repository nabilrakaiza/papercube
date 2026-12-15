"""Few-shot baseline: zero_shot.py plus k solved examples as earlier chat turns.

Examples come from the d1 split (never test; val and d1 have no depth 1-3 states,
so the shallowest usable depth is 4), one per depth in --example-depths, solved
optimally with the BFS table. The same examples are used for every test state.

Usage (from the repo root, after scripts/make_splits.py):
    python scripts/few_shot.py --n-per-depth 2                 # smoke test
    python scripts/few_shot.py --n-per-depth 50 --batch-size 32
    python scripts/few_shot.py --example-depths 4 5 6 7 8 9    # more shots

Outputs (in results/, which git ignores):
    few_shot_k<k>_<model>.jsonl         one line per state: state, depth, raw output, score
    few_shot_k<k>_<model>_summary.json  per-depth metrics + the examples used
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from papercube.bfs import DistanceTable
from papercube.data import load_states
from papercube.evaluate import format_table, score, summarize
from papercube.prompt import (
    ANSWER_PREFIX,
    build_messages,
    completion_text,
    parse_moves,
    state_to_text,
)
from papercube.solve import optimal_solution
from zero_shot import generate, pick_device, sample_per_depth  # same folder


def pick_examples(table, data_dir, depths, seed):
    """One (state, optimal moves) pair per depth, from d1. Uses numpy directly
    so we don't turn 1.8M rows into tuples."""
    data = np.load(data_dir / "splits" / "d1.npz")
    states, dists = data["states"], data["distances"]
    rng = random.Random(seed)
    examples = []
    for d in depths:
        idx = np.flatnonzero(dists == d)
        if len(idx) == 0:
            raise ValueError(f"no d1 states at depth {d}")
        s = tuple(int(x) for x in states[rng.choice(idx.tolist())])
        examples.append((s, optimal_solution(table, s, rng=rng)))
    return examples


def build_fewshot_prompt(tok, examples, state):
    """System prompt, then one user/assistant turn per example, then the real state.
    Assistant turn prefilled with ANSWER_PREFIX, same as build_prompt."""
    system, user = build_messages(state)
    messages = [system]
    for s, moves in examples:
        messages.append({"role": "user", "content": state_to_text(s)})
        messages.append({"role": "assistant", "content": ANSWER_PREFIX + completion_text(moves)})
    messages.append(user)
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return text + ANSWER_PREFIX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--example-depths", type=int, nargs="+", default=[4, 5, 6, 7])
    parser.add_argument("--n-per-depth", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    states, distances = load_states(args.data_dir / "splits" / "test.npz")
    picked = sample_per_depth(states, distances, args.n_per_depth, args.seed)
    examples = pick_examples(table, args.data_dir, args.example_depths, args.seed)
    print(f"{len(picked)} test states, {len(examples)} examples:")
    for s, moves in examples:
        print(f"  depth {len(moves)}: {' '.join(moves)}")

    device = pick_device()
    print(f"Loading {args.model} on {device}...")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    model.eval()

    prompts = [build_fewshot_prompt(tok, examples, s) for s in picked]
    n_tok = len(tok(prompts[0], add_special_tokens=False)["input_ids"])
    print(f"Prompt length: {n_tok} tokens")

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
    name = f"few_shot_k{len(examples)}_{args.model.split('/')[-1]}"
    with open(args.out_dir / f"{name}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    config = {k: str(v) for k, v in vars(args).items()}
    config["examples"] = [{"state": list(s), "moves": m} for s, m in examples]
    (args.out_dir / f"{name}_summary.json").write_text(
        json.dumps({"config": config, "summary": summary}, indent=2)
    )
    print(f"\nSaved to {args.out_dir}/{name}*.json*")
    print("\nA few raw outputs:")
    for r in records[:: max(1, len(records) // 5)][:5]:
        print(f"  depth {r['depth']}: {r['output']!r}")


if __name__ == "__main__":
    main()
