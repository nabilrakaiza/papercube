"""Spec for papercube.solve. Slow: run with `pytest -m slow`."""

import random

import pytest

from papercube.cube import MOVES, SOLVED, apply_move, apply_moves, is_solved
from papercube.solve import optimal_moves, optimal_solution

pytestmark = pytest.mark.slow


def random_states(n, seed, min_len=0, max_len=20):
    rng = random.Random(seed)
    for _ in range(n):
        yield apply_moves(SOLVED, [rng.choice(MOVES) for _ in range(rng.randint(min_len, max_len))])


def path_states(state, moves):
    """States visited after each move (start excluded)."""
    out = []
    for m in moves:
        state = apply_move(state, m)
        out.append(state)
    return out


# --- optimal_moves -----------------------------------------------------------


def test_optimal_moves_of_solved_is_empty(table):
    assert optimal_moves(table, SOLVED) == []


def test_optimal_moves_are_exactly_the_improving_moves(table):
    for state in random_states(1000, seed=0):
        d = table.distance(state)
        expected = [m for m in MOVES if table.distance(apply_move(state, m)) == d - 1]
        assert optimal_moves(table, state) == expected  # same moves, in MOVES order
        if d > 0:
            assert expected  # every unsolved state has at least one improving move


# --- optimal_solution --------------------------------------------------------


def test_solution_of_solved_is_empty(table):
    assert optimal_solution(table, SOLVED) == []


def test_solution_is_optimal_and_solves(table):
    for state in random_states(1000, seed=1):
        sol = optimal_solution(table, state)
        assert len(sol) == table.distance(state)
        assert all(m in MOVES for m in sol)
        assert is_solved(apply_moves(state, sol))


def test_every_step_reduces_distance_by_one(table):
    for state in random_states(300, seed=2, min_len=8):
        sol = optimal_solution(table, state, rng=random.Random(0))
        ds = [table.distance(state)] + [table.distance(s) for s in path_states(state, sol)]
        assert ds == list(range(ds[0], -1, -1))


def test_seeded_rng_is_reproducible(table):
    for state in random_states(100, seed=3, min_len=8):
        a = optimal_solution(table, state, rng=random.Random(42))
        b = optimal_solution(table, state, rng=random.Random(42))
        assert a == b


def test_rng_breaks_ties_differently(table):
    # Pick deep states with at least 2 optimal first moves (so >= 2 optimal solutions exist);
    # different seeds should then find different solutions. Choosing by property, not by
    # index, keeps this independent of the sticker layout.
    candidates = [s for s in random.Random(6).sample(table.states_at(9), 200)
                  if len(optimal_moves(table, s)) >= 2][:10]
    assert candidates
    for state in candidates:
        sols = {tuple(optimal_solution(table, state, rng=random.Random(seed))) for seed in range(20)}
        assert len(sols) >= 2


def test_avoid_is_respected(table):
    rng = random.Random(4)
    for state in random.Random(5).sample(table.states_at(7), 200):
        first = optimal_solution(table, state, rng=rng)
        blocked = path_states(state, first)[0]  # block the first state on that path
        sol = optimal_solution(table, state, avoid={blocked}, rng=rng)
        if sol is not None:
            assert len(sol) == table.distance(state)
            assert is_solved(apply_moves(state, sol))
            assert blocked not in path_states(state, sol)


def test_returns_none_when_every_route_is_blocked(table):
    state = table.states_at(6)[0]
    children = [apply_move(state, m) for m in optimal_moves(table, state)]
    assert optimal_solution(table, state, avoid=set(children)) is None


def test_start_and_solved_are_never_blocked(table):
    state = table.states_at(5)[10]
    sol = optimal_solution(table, state, avoid={state, SOLVED})
    assert sol is not None and len(sol) == 5
