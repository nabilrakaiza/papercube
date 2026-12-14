"""Spec for papercube.split. Slow: run with `pytest -m slow`."""

import random

import pytest

from papercube.cube import SOLVED
from papercube.solve import optimal_moves, optimal_solution
from papercube.cube import apply_move
from papercube.split import MIN_DISJOINT_DEPTH, avoid_set, build_splits, build_test_states

pytestmark = pytest.mark.slow

STARTS = {11: 100, 10: 100}
VAL_SIZE = 1000
SEED = 0


@pytest.fixture(scope="module")
def test_states(table):
    return build_test_states(table, STARTS, seed=SEED)


@pytest.fixture(scope="module")
def splits(table, test_states):
    return build_splits(table, test_states, val_size=VAL_SIZE, seed=SEED)


# --- build_test_states ------------------------------------------------------


def test_min_disjoint_depth():
    assert MIN_DISJOINT_DEPTH == 7


def test_most_states_are_kept_for_training(table, splits):
    # Guards against a disjointness rule so strict that training data disappears.
    assert len(splits["dropped"]) < 0.05 * len(table)


def test_test_states_are_unsolved_tuples(table, test_states):
    assert isinstance(test_states, set)
    assert SOLVED not in test_states
    assert all(isinstance(s, tuple) and len(s) == 24 for s in test_states)
    assert all(table.distance(s) >= 1 for s in test_states)


def test_start_counts(table, test_states):
    by_depth = {}
    for s in test_states:
        by_depth.setdefault(table.distance(s), []).append(s)
    assert len(by_depth[11]) == STARTS[11]  # only starts can be at depth 11
    assert len(by_depth[10]) >= STARTS[10]  # starts plus states on paths from depth 11
    assert set(by_depth) == set(range(1, 12))  # every depth 1..11 is covered


def test_test_states_lie_on_paths(table, test_states):
    # Every test state above depth 1 has an optimal next state that is also a test state.
    for s in test_states:
        if table.distance(s) >= 2:
            assert any(apply_move(s, m) in test_states for m in optimal_moves(table, s))


def test_test_states_are_seeded(table, test_states):
    assert build_test_states(table, STARTS, seed=SEED) == test_states
    assert build_test_states(table, STARTS, seed=SEED + 1) != test_states


def test_avoid_set_drops_shallow_states(table, test_states):
    avoid = avoid_set(table, test_states)
    assert avoid == {s for s in test_states if table.distance(s) >= MIN_DISJOINT_DEPTH}


# --- build_splits -------------------------------------------------------------


def test_split_keys(splits):
    assert set(splits) == {"test", "val", "d1", "d2", "dropped"}


def test_test_split_matches_test_states(splits, test_states):
    assert set(splits["test"]) == test_states
    assert len(splits["test"]) == len(test_states)


def test_sizes(splits):
    assert len(splits["val"]) == VAL_SIZE
    assert abs(len(splits["d1"]) - len(splits["d2"])) <= 1


def test_splits_partition_all_unsolved_states(table, splits):
    seen = set()
    total = 0
    for name in ("test", "val", "d1", "d2", "dropped"):
        part = set(splits[name])
        assert len(part) == len(splits[name]), f"duplicates in {name}"
        assert not (seen & part), f"{name} overlaps an earlier split"
        seen |= part
        total += len(part)
    assert SOLVED not in seen
    assert total == len(table) - 1  # every state except solved, exactly once


def test_no_leak_into_training(table, splits, test_states):
    # Every training state must have an optimal solution that avoids test states.
    avoid = avoid_set(table, test_states)
    rng = random.Random(1)
    train = splits["val"] + splits["d1"] + splits["d2"]
    for s in rng.sample(train, 500):
        sol = optimal_solution(table, s, avoid=avoid)
        assert sol is not None and len(sol) == table.distance(s)


def test_dropped_states_really_have_no_clean_solution(table, splits, test_states):
    avoid = avoid_set(table, test_states)
    rng = random.Random(2)
    dropped = splits["dropped"]
    for s in rng.sample(dropped, min(200, len(dropped))):
        assert optimal_solution(table, s, avoid=avoid) is None


def test_splits_are_seeded(table, test_states, splits):
    again = build_splits(table, test_states, val_size=VAL_SIZE, seed=SEED)
    assert again["val"] == splits["val"] and again["d1"][:100] == splits["d1"][:100]
