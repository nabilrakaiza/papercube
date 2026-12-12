"""Train / val / test splits, path-disjoint in the style of Gupta et al. (EMNLP 2026 Findings).

Spec (enforced by tests/test_split.py, run with `pytest -m slow`):

Test set
- build_test_states(table, starts_per_depth, seed) -> set of states.
  starts_per_depth maps a depth to how many start states to sample at it, e.g. {11: 2644, 10: 3000}.
  With random.Random(seed): for each depth in ascending order, sample that many distinct starts
  from table.states_at(depth); follow one optimal solution from each (optimal_solution with
  the same rng); add the start and every state on the path except SOLVED.

Disjointness
- MIN_DISJOINT_DEPTH = 2. Every path to solved ends in a depth-1 state, so states this close to
  solved can't be kept out of training (Gupta et al. hit the same limit).
- avoid_set(table, test_states) = the test states at distance >= MIN_DISJOINT_DEPTH.

Splits
- build_splits(table, test_states, val_size, seed) -> dict with keys
  "test", "val", "d1", "d2", "dropped", each a list of states:
    * "test":    the test states.
    * training candidates: every other unsolved state that has an optimal solution avoiding
      avoid_set(...). Shuffle them with random.Random(seed); the first val_size go to "val",
      the rest are split in half into "d1" (SFT) and "d2" (DPO / GRPO).
    * "dropped": unsolved non-test states with no such solution.
  Together the five lists contain every state except SOLVED, exactly once.

Hint: calling optimal_solution(avoid=...) for 3.6M states is too slow in pure Python. Instead,
go layer by layer from distance 1 upwards: a state has a clean route if it is not in the avoid
set (or is the start) and at least one optimal next state has a clean route.
"""

import random

from papercube.bfs import DistanceTable
from papercube.solve import optimal_solution  # noqa: F401

MIN_DISJOINT_DEPTH = 2


def avoid_set(table: DistanceTable, test_states: set[tuple[int, ...]]) -> set[tuple[int, ...]]:
    raise NotImplementedError


def build_test_states(
    table: DistanceTable, starts_per_depth: dict[int, int], seed: int
) -> set[tuple[int, ...]]:
    raise NotImplementedError


def build_splits(
    table: DistanceTable, test_states: set[tuple[int, ...]], val_size: int, seed: int
) -> dict[str, list[tuple[int, ...]]]:
    raise NotImplementedError
