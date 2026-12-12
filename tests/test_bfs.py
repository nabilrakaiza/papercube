"""Spec for papercube.bfs. Slow: run with `pytest -m slow`."""

import random

import pytest

from papercube.bfs import DistanceTable
from papercube.cube import MOVES, SOLVED, apply_move, apply_moves

pytestmark = pytest.mark.slow

# Number of 2x2 states at each optimal distance (half-turn metric), 0..11.
EXPECTED_COUNTS = [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644]


def test_total_states(table):
    assert len(table) == 3_674_160 == sum(EXPECTED_COUNTS)


def test_solved_is_zero(table):
    assert table.distance(SOLVED) == 0


@pytest.mark.parametrize("move", MOVES)
def test_one_move_away(table, move):
    assert table.distance(apply_move(SOLVED, move)) == 1


def test_random_walks_are_upper_bounds(table):
    rng = random.Random(0)
    for _ in range(2000):
        k = rng.randint(0, 15)
        state = apply_moves(SOLVED, [rng.choice(MOVES) for _ in range(k)])
        assert table.distance(state) <= min(k, 11)


def test_neighbours_differ_by_at_most_one(table):
    rng = random.Random(1)
    for _ in range(2000):
        state = apply_moves(SOLVED, [rng.choice(MOVES) for _ in range(rng.randint(0, 20))])
        d = table.distance(state)
        neighbour_ds = [table.distance(apply_move(state, m)) for m in MOVES]
        assert all(abs(d - nd) <= 1 for nd in neighbour_ds)
        if d > 0:
            assert min(neighbour_ds) == d - 1  # some move gets strictly closer


def test_distance_distribution(table):
    assert table.counts() == EXPECTED_COUNTS


# --- states_at -------------------------------------------------------------


def test_states_at_zero_is_solved(table):
    assert table.states_at(0) == [SOLVED]


@pytest.mark.parametrize("d", range(12))
def test_states_at_counts(table, d):
    assert len(table.states_at(d)) == EXPECTED_COUNTS[d]


@pytest.mark.parametrize("d", [1, 2, 5, 11])
def test_states_at_are_sorted_tuples_at_that_distance(table, d):
    states = table.states_at(d)
    assert states == sorted(states)  # deterministic order, so seeded sampling is reproducible
    rng = random.Random(d)
    for s in rng.sample(states, min(200, len(states))):
        assert isinstance(s, tuple) and len(s) == 24
        assert table.distance(s) == d


# --- save / load -----------------------------------------------------------


def test_save_load_roundtrip(table, tmp_path):
    path = tmp_path / "dist_table"
    table.save(path)
    loaded = DistanceTable.load(path)
    assert len(loaded) == len(table)
    assert loaded.counts() == table.counts()
    rng = random.Random(3)
    for _ in range(1000):
        state = apply_moves(SOLVED, [rng.choice(MOVES) for _ in range(rng.randint(0, 20))])
        assert loaded.distance(state) == table.distance(state)
