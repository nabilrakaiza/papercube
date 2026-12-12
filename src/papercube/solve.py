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
from papercube.cube import MOVES, apply_move


def optimal_moves(table: DistanceTable, state: tuple[int, ...]) -> list[str]:
    distance = table.distance(state)
    if distance == 0:
        return []

    result = []
    for move in MOVES:
        if table.distance(apply_move(state, move)) == distance - 1:
            result.append(move)
    return result


def optimal_solution(
    table: DistanceTable,
    state: tuple[int, ...],
    avoid: set[tuple[int, ...]] | None = None,
    rng: random.Random | None = None,
) -> list[str] | None:
    if table.distance(state) == 0:
        return []

    # Depth-first search over optimal moves. Each stack entry is (state, moves so far).
    # A state's chance of reaching solved doesn't depend on the path taken to it, so each
    # state only needs to be explored once.
    stack = [(state, ())]
    explored = {state}

    while stack:
        current, moves = stack.pop()

        opt_moves = optimal_moves(table, current)
        if rng is not None:
            rng.shuffle(opt_moves)

        # Push in reverse so the stack pops moves in their original order.
        for move in reversed(opt_moves):
            new_state = apply_move(current, move)
            new_moves = moves + (move,)

            if table.distance(new_state) == 0:  # SOLVED is never blocked
                return list(new_moves)

            if (avoid is None or new_state not in avoid) and new_state not in explored:
                stack.append((new_state, new_moves))
                explored.add(new_state)

    return None
