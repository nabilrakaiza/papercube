"""Turn sampled answers into DPO pairs, and check them for shortcuts. No GPU needed.

Usage (from the repo root, after scripts/sample_answers.py):
    python scripts/make_pairs.py

Output: data/dpo/pairs.npz (see papercube.dpo.pick_pairs), and a table per depth:
    with pair      cubes that had both a good and a bad answer
    good / bad len average number of moves. If these differ a lot, DPO can win by learning
                   "write longer answers" instead of anything about the cube
    not optimal    good answers that solve the cube in more moves than needed
    differ at 1    pairs whose very first move differs, so they teach the first move
"""

import argparse
from pathlib import Path

import numpy as np

from papercube.dpo import first_difference, load_samples, pick_pairs


def report(samples, pairs) -> None:
    n_good, n_bad = (pairs["good"] >= 0).sum(axis=1), (pairs["bad"] >= 0).sum(axis=1)
    differ = first_difference(pairs["good"], pairs["bad"])
    print(f"{'depth':>5} {'cubes':>7} {'with pair':>10} {'pairs':>7} {'good len':>9} {'bad len':>8} "
          f"{'not optimal':>12} {'differ at 1':>12}")
    for d in [*np.unique(samples["distances"]), None]:
        cubes = np.ones(len(samples["distances"]), bool) if d is None else samples["distances"] == d
        rows = np.ones(len(pairs["distances"]), bool) if d is None else pairs["distances"] == d
        line = f"{'all' if d is None else d:>5} {cubes.sum():>7}"
        if rows.any():
            n_cubes = len(np.unique(pairs["cube"][rows]))
            line += (f" {n_cubes:>10} {rows.sum():>7} {n_good[rows].mean():>9.2f} {n_bad[rows].mean():>8.2f}"
                     f" {100 * (n_good > pairs['distances'])[rows].mean():>11.1f}%"
                     f" {100 * (differ == 0)[rows].mean():>11.1f}%")
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--samples", default="samples", help="folder inside data/dpo")
    parser.add_argument("--out", default="pairs", help="file name inside data/dpo")
    parser.add_argument("--max-per-cube", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    samples = load_samples(args.data_dir / "dpo" / args.samples)
    pairs = pick_pairs(samples, args.max_per_cube, np.random.default_rng(args.seed))
    path = args.data_dir / "dpo" / f"{args.out}.npz"
    np.savez_compressed(path, **pairs)
    report(samples, pairs)
    print(f"\nSaved {len(pairs['cube'])} pairs to {path}")


if __name__ == "__main__":
    main()
