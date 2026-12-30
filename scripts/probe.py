"""Probe one model: can a linear classifier read the cube from its activations?

Usage (from the repo root, on a GPU; needs data/splits and data/dist_table.pkl):
    python scripts/probe.py --model Qwen/Qwen3-0.6B                       # control
    python scripts/probe.py --model checkpoints/sft_det_500k/step_007812
    python scripts/probe.py --model checkpoints/sft_letters_500k/step_007812 --notation letters

The cubes are the last --n-pool states of d2, so DPO and GRPO must not train on those.
Only cubes of depth --depth are used, so step t always means "depth - t moves to go".

Output: results/probe_<name>.json with accuracy for every layer and step, plus a table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from papercube.bfs import DistanceTable
from papercube.probe import (
    collect_activations,
    fit_probe,
    majority_accuracy,
    probe_accuracy,
    standardize,
    states_along,
    step_positions,
)
from papercube.prompt import NOTATIONS
from papercube.solve import optimal_solution


def load_examples(args):
    """List of (state, solution) from the reserved end of d2, all of depth args.depth."""
    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    with np.load(args.data_dir / "splits" / "d2.npz") as f:
        states, dists = f["states"][-args.n_pool :], f["distances"][-args.n_pool :]
    states = states[dists == args.depth][: args.n_train + args.n_test]
    if len(states) < args.n_train + args.n_test:
        raise ValueError(f"only {len(states)} states of depth {args.depth}, raise --n-pool")
    tuples = [tuple(int(x) for x in row) for row in states]
    return [(s, optimal_solution(table, s)) for s in tuples]


@torch.no_grad()
def all_activations(model, tok, examples, args, device):
    """(layers + 1, n_examples, n_steps + 1, hidden) as fp16 on the CPU."""
    chunks = []
    for i in range(0, len(examples), args.batch_size):
        rows = [step_positions(tok, s, m, args.n_steps, args.notation) for s, m in examples[i : i + args.batch_size]]
        width = max(len(ids) for ids, _ in rows)
        input_ids = torch.tensor([ids + [tok.pad_token_id] * (width - len(ids)) for ids, _ in rows])
        attention_mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in rows])
        positions = torch.tensor([pos for _, pos in rows])
        acts = collect_activations(model, input_ids.to(device), attention_mask.to(device), positions.to(device))
        chunks.append(acts.to("cpu", torch.float16))
        if (i // args.batch_size) % 50 == 0:
            print(f"  activations {i + len(rows)}/{len(examples)}", flush=True)
    return torch.cat(chunks, dim=1)


def print_table(title, values, n_steps):
    print(f"\n{title}")
    print("layer " + " ".join(f"  t={t:<3}" for t in range(n_steps + 1)))
    for layer, row in enumerate(values):
        print(f"{layer:>5} " + " ".join("     - " if v is None else f"{v:6.1%} " for v in row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--notation", choices=NOTATIONS, default="standard")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--name", default=None, help="output name (default: from --model and --notation)")
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n-steps", type=int, default=5, help="probe after 0..n-steps moves")
    parser.add_argument("--n-train", type=int, default=16_000)
    parser.add_argument("--n-test", type=int, default=4_000)
    parser.add_argument("--n-pool", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    examples = load_examples(args)
    # colours[i, t] = the 24 sticker colours of example i after t moves
    colours = np.array([states_along(s, m, args.n_steps) for s, m in examples], dtype=np.int64)
    changed = colours != colours[:, :1]
    print(f"{len(examples)} cubes of depth {args.depth}, steps 0..{args.n_steps}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device).eval()
    acts = all_activations(model, tok, examples, args, device)
    del model

    n = args.n_train
    steps = range(args.n_steps + 1)
    baselines = {
        "majority": [majority_accuracy(colours[:n, t], colours[n:, t]) for t in steps],
        "stale": [float((~changed[n:, t]).mean()) for t in steps],
        "majority_changed": [
            majority_accuracy(colours[:n, t], colours[n:, t], changed[n:, t]) if t else None for t in steps
        ],
    }
    accuracy, accuracy_changed = [], []
    start = time.time()
    for layer in range(len(acts)):
        accuracy.append([])
        accuracy_changed.append([])
        for t in steps:
            X = acts[layer, :, t].to(device, torch.float32)
            Y = torch.from_numpy(colours[:, t]).to(device)
            mask = torch.from_numpy(changed[n:, t]).to(device)
            X_train, X_test = standardize(X[:n], X[n:])
            probe = fit_probe(X_train, Y[:n])
            with torch.no_grad():
                accuracy[-1].append(probe_accuracy(probe, X_test, Y[n:]))
                accuracy_changed[-1].append(probe_accuracy(probe, X_test, Y[n:], mask) if t else None)
        print(f"  layer {layer}/{len(acts) - 1} ({time.time() - start:.0f}s)", flush=True)

    print_table("Accuracy, all stickers", accuracy, args.n_steps)
    print("major " + " ".join(f"{v:6.1%} " for v in baselines["majority"]))
    print("stale " + " ".join(f"{v:6.1%} " for v in baselines["stale"]))
    print_table("Accuracy, only stickers that changed since the prompt", accuracy_changed, args.n_steps)
    print("major " + " ".join("     - " if v is None else f"{v:6.1%} " for v in baselines["majority_changed"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or "_".join(Path(args.model).parts[-2:]) + ("_letters" if args.notation == "letters" else "")
    path = args.out_dir / f"probe_{name}.json"
    config = {k: str(v) for k, v in vars(args).items()}
    path.write_text(json.dumps(
        {"config": config, "accuracy": accuracy, "accuracy_changed": accuracy_changed, "baselines": baselines}, indent=2
    ))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
