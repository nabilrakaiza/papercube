"""Spec for papercube.data (fast: uses a tiny fake table, no BFS needed)."""

from papercube.cube import SOLVED, apply_move, apply_moves
from papercube.data import load_states, save_states


class FakeTable:
    def __init__(self, dist):
        self._dist = {tuple(s): d for s, d in dist.items()}

    def distance(self, state):
        return self._dist[tuple(state)]


def test_save_load_roundtrip(tmp_path):
    states = [SOLVED, apply_move(SOLVED, "R"), apply_moves(SOLVED, ["R", "U"])]
    table = FakeTable({states[0]: 0, states[1]: 1, states[2]: 2})
    path = tmp_path / "split.npz"
    save_states(path, table, states)
    loaded, distances = load_states(path)
    assert loaded == states
    assert distances == [0, 1, 2]
    assert all(isinstance(s, tuple) and isinstance(s[0], int) for s in loaded)


def test_empty_list(tmp_path):
    path = tmp_path / "empty.npz"
    save_states(path, FakeTable({}), [])
    assert load_states(path) == ([], [])
