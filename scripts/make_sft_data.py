"""Build SFT data: training states from d1 with their optimal solutions, plus val.

Usage (from the repo root, after scripts/make_splits.py; a few minutes on CPU):
    python scripts/make_sft_data.py
    python scripts/make_sft_data.py --n-train 500000 --keep-all-below 7 --seed 0
    python scripts/make_sft_data.py --all --name sft_full      # all 1.8M states of d1
    python scripts/make_sft_data.py --mix 5:30000 6:90000 9:200000 --name sft_mix   # per depth

Targets use the deterministic optimal solver (rng=None): when several shortest solutions
exist, it always takes the first in MOVES order, so every state's label follows the same
rule.

Outputs:
    (data/sft/ is the default folder, change it with --name)
    data/sft/train.npz   n-train states from d1: all with depth < keep-all-below, the rest
                         sampled uniformly from the deeper ones
    data/sft/val.npz     every val state, for validation loss
    data/sft/meta.json   settings and per-depth counts
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from papercube.bfs import DistanceTable
from papercube.solve import optimal_solution
from papercube.sft import MAX_MOVES, encode_moves, mix_indices, save_sft, select_indices


def solve_all(table: DistanceTable, states: np.ndarray, distances: np.ndarray) -> np.ndarray:
    moves = np.empty((len(states), MAX_MOVES), dtype=np.int8)
    start = time.time()
    for i, row in enumerate(states):
        sol = optimal_solution(table, tuple(int(x) for x in row))
        assert len(sol) == distances[i], "solver returned a non-optimal solution"
        moves[i] = encode_moves(sol)
        if (i + 1) % 50_000 == 0:
            print(f"  {i + 1}/{len(states)} ({time.time() - start:.0f}s)", flush=True)
    return moves


def per_depth(distances: np.ndarray) -> dict[str, int]:
    return {str(d): int((distances == d).sum()) for d in range(MAX_MOVES + 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--n-train", type=int, default=500_000)
    parser.add_argument("--all", action="store_true", help="use every state of d1 (ignores --n-train)")
    parser.add_argument("--mix", nargs="+", metavar="DEPTH:N", default=None,
                        help="states per depth, repeated if there aren't enough (ignores --n-train)")
    parser.add_argument("--name", default="sft", help="output folder inside the data dir")
    parser.add_argument("--keep-all-below", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.data_dir / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading distance table...")
    table = DistanceTable.load(args.data_dir / "dist_table.pkl")

    with np.load(args.data_dir / "splits" / "d1.npz") as f:
        d1_states, d1_dists = f["states"], f["distances"]
    rng = np.random.default_rng(args.seed)
    if args.mix:
        counts = {int(d): int(n) for d, n in (item.split(":") for item in args.mix)}
        idx = mix_indices(d1_dists, counts, rng)
        print(f"{len(idx)} examples, {len(np.unique(idx))} different states")
    else:
        idx = select_indices(d1_dists, len(d1_dists) if args.all else args.n_train, args.keep_all_below, rng)
    states, dists = d1_states[idx], d1_dists[idx]
    print(f"Solving {len(states)} training states...")
    save_sft(out_dir / "train.npz", states, dists, solve_all(table, states, dists))

    with np.load(args.data_dir / "splits" / "val.npz") as f:
        val_states, val_dists = f["states"], f["distances"]
    print(f"Solving {len(val_states)} val states...")
    save_sft(out_dir / "val.npz", val_states, val_dists, solve_all(table, val_states, val_dists))

    meta = {
        **{k: str(v) for k, v in vars(args).items()},
        "tie_break": "deterministic (first optimal move in MOVES order)",
        "per_depth": {"train": per_depth(dists), "val": per_depth(val_dists)},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n{'depth':>5} {'train':>8} {'val':>6}")
    for d in range(MAX_MOVES + 1):
        t, v = meta["per_depth"]["train"][str(d)], meta["per_depth"]["val"][str(d)]
        if t or v:
            print(f"{d:>5} {t:>8} {v:>6}")
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
