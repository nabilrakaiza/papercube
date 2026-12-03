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

from papercube.cube import MOVES, SOLVED, apply_move  # noqa: F401


class DistanceTable:
    def distance(self, state: tuple[int, ...]) -> int:
        """Optimal number of moves from state to solved."""
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of states in the table."""
        raise NotImplementedError

    def counts(self) -> list[int]:
        """counts()[d] = number of states at distance d, for d = 0..max distance."""
        raise NotImplementedError


def build_distance_table() -> DistanceTable:
    raise NotImplementedError
