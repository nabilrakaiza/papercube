"""Build the BFS table and the train/val/test splits, and save them under data/.

Usage (from the repo root, takes a few minutes the first time):
    python scripts/make_splits.py
    python scripts/make_splits.py --depth11 2644 --depth10 3000 --val-size 5000 --seed 0

Outputs:
    data/dist_table.pkl            BFS distance table (reused on later runs)
    data/splits/{test,val,d1,d2,dropped}.npz
    data/splits/meta.json          settings + sizes + per-depth counts of every split
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from papercube.bfs import DistanceTable, build_distance_table
from papercube.data import save_states
from papercube.split import MIN_DISJOINT_DEPTH, build_splits, build_test_states

SPLITS = ["test", "val", "d1", "d2", "dropped"]


def get_table(path: Path, rebuild: bool) -> DistanceTable:
    if path.exists() and not rebuild:
        print(f"Loading distance table from {path}")
        return DistanceTable.load(path)
    print("Building distance table (BFS, about a minute)...")
    table = build_distance_table()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.save(path)
    print(f"Saved to {path}")
    return table


def print_summary(table: DistanceTable, splits: dict) -> dict:
    max_d = len(table.counts()) - 1
    per_depth = {}
    header = f"{'split':>8} {'total':>10} " + " ".join(f"{d:>8}" for d in range(1, max_d + 1))
    print("\nStates per split and depth:")
    print(header)
    for name in SPLITS:
        c = Counter(table.distance(s) for s in splits[name])
        per_depth[name] = {d: c.get(d, 0) for d in range(1, max_d + 1)}
        row = " ".join(f"{c.get(d, 0):>8,}" for d in range(1, max_d + 1))
        print(f"{name:>8} {len(splits[name]):>10,} {row}")
    return per_depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--depth11", type=int, default=2644, help="test starts at depth 11 (max 2644)")
    parser.add_argument("--depth10", type=int, default=3000, help="test starts at depth 10")
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rebuild-table", action="store_true", help="ignore a saved table")
    args = parser.parse_args()

    start = time.time()
    table = get_table(args.data_dir / "dist_table.pkl", args.rebuild_table)

    starts = {11: args.depth11, 10: args.depth10}
    print(f"Building test states from starts {starts} (seed {args.seed})...")
    test_states = build_test_states(table, starts, seed=args.seed)

    print("Building splits...")
    splits = build_splits(table, test_states, val_size=args.val_size, seed=args.seed)

    out_dir = args.data_dir / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        save_states(out_dir / f"{name}.npz", table, splits[name])

    per_depth = print_summary(table, splits)
    meta = {
        "seed": args.seed,
        "test_starts": starts,
        "val_size": args.val_size,
        "min_disjoint_depth": MIN_DISJOINT_DEPTH,
        "sizes": {name: len(splits[name]) for name in SPLITS},
        "per_depth": per_depth,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {out_dir}/ in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
