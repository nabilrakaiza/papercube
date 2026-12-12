"""Optimal 2x2 solutions, read off the BFS distance table.

Spec (enforced by tests/test_solve.py, run with `pytest -m slow`):

- optimal_moves(table, state): every move in MOVES that takes state one step closer to
  solved (distance d -> d - 1), in MOVES order. Empty for the solved state.
- optimal_solution(table, state, avoid=None, rng=None): a list of exactly
  table.distance(state) moves that solves the cube.
    * rng=None: deterministic (always try optimal moves in MOVES order).
      rng=random.Random(seed): try optimal moves in a shuffled order, so different seeds
      give different optimal solutions (there are usually many).
    * avoid: a set of states the solution must not pass through. Only the states strictly
      between start and solved are checked: the start state and SOLVED are never blocked.
    * Returns None if every optimal route goes through a state in avoid.

Hint: an optimal solution only ever steps from distance d to d - 1, so this is a depth-first
search over optimal moves with backtracking. Remember dead ends (states with no clean route)
so you never explore them twice.
"""

import random

from papercube.bfs import DistanceTable
from papercube.cube import MOVES, apply_move  # noqa: F401


def optimal_moves(table: DistanceTable, state: tuple[int, ...]) -> list[str]:
    raise NotImplementedError


def optimal_solution(
    table: DistanceTable,
    state: tuple[int, ...],
    avoid: set[tuple[int, ...]] | None = None,
    rng: random.Random | None = None,
) -> list[str] | None:
    raise NotImplementedError
