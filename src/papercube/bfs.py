"""Optimal distance (half-turn metric) from every 2x2 state to solved.

Spec (enforced by tests/test_bfs.py, run with `pytest -m slow`):

- build_distance_table() runs BFS backwards from SOLVED over the 9 MOVES and returns a
  DistanceTable covering all 3,674,160 reachable states.
- distance(SOLVED) == 0 and the maximum distance is 11 ("God's number" for the 2x2 in
  half-turn metric).

Memory hint: a plain dict keyed by 24-int tuples needs well over 1 GB. Cheaper options:
key by bytes(state), or (best) map each state to an integer index from its corner
permutation (7! = 5040) and orientation (3^6 = 729) and store distances in a numpy int8
array of 5040 * 729 = 3,674,160 entries. Start simple, optimise once tests pass.
"""

import pickle
from collections import deque

from papercube.cube import MOVES, SOLVED, apply_move


class DistanceTable:
    def __init__(self, dist: dict[bytes, int]):
        self._dist = dist

    def distance(self, state: tuple[int, ...]) -> int:
        """Optimal number of moves from state to solved."""
        return self._dist[bytes(state)]

    def __len__(self) -> int:
        """Number of states in the table."""
        return len(self._dist)

    def counts(self) -> list[int]:
        """counts()[d] = number of states at distance d, for d = 0..max distance."""
        res = [0] * (max(self._dist.values()) + 1)
        for d in self._dist.values():
            res[d] += 1
        return res

    def items(self):
        """Yield (state, distance) pairs in BFS order, so distances never decrease.

        The dict was filled by BFS (and pickle keeps that order on load), so this walks
        depth 0, then all of depth 1, then depth 2, ... in a single pass.
        """
        for key, distance in self._dist.items():
            yield tuple(key), distance

    def states_at(self, d: int) -> list[tuple[int, ...]]:
        """All states at distance d, as tuples, sorted ascending (so seeded sampling is
        reproducible)."""
        result = []

        for key, value in self._dist.items():
            if value == d: 
                result.append(tuple(key))

        result.sort()
        return result

    def save(self, path) -> None:
        """Write the table to path as a pickle of the bytes -> distance dict."""
        with open(path, "wb") as f:
            pickle.dump(self._dist, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> "DistanceTable":
        """Read a table written by save(). Only load files you created yourself:
        unpickling runs code from the file."""
        with open(path, "rb") as f:
            return cls(pickle.load(f))


def build_distance_table() -> DistanceTable:
    dist = {bytes(SOLVED): 0}

    queue = deque()

    queue.append(bytes(SOLVED))

    while queue:
        curr_b = queue.popleft()
        curr = tuple(curr_b)
        curr_dist = dist[curr_b]

        for move in MOVES:
            nb = bytes(apply_move(curr, move))
            if nb not in dist:
                dist[nb] = curr_dist + 1
                queue.append(nb)

    return DistanceTable(dist)
