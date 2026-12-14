"""Saving and loading state lists (e.g. the train/val/test splits) as compact .npz files.

Each file holds:
- states:    uint8 array of shape (N, 24), one row per state (sticker colours 0..5)
- distances: uint8 array of shape (N,), the optimal distance of each state
"""

from pathlib import Path

import numpy as np

from papercube.bfs import DistanceTable

State = tuple[int, ...]


def save_states(path: str | Path, table: DistanceTable, states: list[State]) -> None:
    states_arr = np.array(states, dtype=np.uint8).reshape(-1, 24)
    distances = np.array([table.distance(s) for s in states], dtype=np.uint8)
    np.savez_compressed(path, states=states_arr, distances=distances)


def load_states(path: str | Path) -> tuple[list[State], list[int]]:
    """Return (states, distances) as plain Python tuples and ints, in saved order."""
    with np.load(path) as f:
        states = [tuple(int(x) for x in row) for row in f["states"]]
        distances = [int(d) for d in f["distances"]]
    return states, distances
