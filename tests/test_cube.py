"""Spec for papercube.cube. These tests only use the public API, so they hold for any
sticker order you choose."""

import random
from collections import Counter

import pytest

from papercube.cube import MOVES, SOLVED, apply_move, apply_moves, inverse, is_solved

QUARTER = ["U", "R", "F"]


def random_moves(rng, n):
    return [rng.choice(MOVES) for _ in range(n)]


def test_moves_list():
    assert MOVES == ["U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"]


def test_solved_has_4_stickers_of_each_colour():
    assert len(SOLVED) == 24
    assert Counter(SOLVED) == {c: 4 for c in range(6)}


def test_solved_is_solved():
    assert is_solved(SOLVED)


@pytest.mark.parametrize("move", MOVES)
def test_every_move_unsolves(move):
    assert not is_solved(apply_move(SOLVED, move))


@pytest.mark.parametrize("move", MOVES)
def test_returns_tuple_and_does_not_mutate(move):
    state = SOLVED
    result = apply_move(state, move)
    assert isinstance(result, tuple) and len(result) == 24
    assert state == SOLVED


def test_invalid_move_raises():
    with pytest.raises(ValueError):
        apply_move(SOLVED, "D")


@pytest.mark.parametrize("face", QUARTER)
def test_quarter_turn_has_order_4(face):
    state = SOLVED
    for k in range(1, 5):
        state = apply_move(state, face)
        assert is_solved(state) == (k == 4)


@pytest.mark.parametrize("face", QUARTER)
def test_half_and_prime_turns_are_repeated_quarters(face):
    s = apply_move(SOLVED, "R" if face != "R" else "U")  # start from a non-solved state
    assert apply_move(s, face + "2") == apply_moves(s, [face, face])
    assert apply_move(s, face + "'") == apply_moves(s, [face, face, face])


@pytest.mark.parametrize("move", MOVES)
def test_inverse_undoes_move(move):
    assert inverse(inverse(move)) == move
    assert apply_moves(SOLVED, [move, inverse(move)]) == SOLVED
    assert apply_moves(SOLVED, [inverse(move), move]) == SOLVED


def test_inverse_values():
    assert inverse("R") == "R'"
    assert inverse("R'") == "R"
    assert inverse("R2") == "R2"


def test_apply_moves_empty_and_sequential():
    rng = random.Random(0)
    moves = random_moves(rng, 20)
    expected = SOLVED
    for m in moves:
        expected = apply_move(expected, m)
    assert apply_moves(SOLVED, []) == SOLVED
    assert apply_moves(SOLVED, moves) == expected


def test_faces_do_not_commute():
    assert apply_moves(SOLVED, ["U", "R"]) != apply_moves(SOLVED, ["R", "U"])


def test_sexy_move_has_order_6():
    sexy = ["R", "U", "R'", "U'"]
    for k in range(1, 7):
        assert is_solved(apply_moves(SOLVED, sexy * k)) == (k == 6)


@pytest.mark.parametrize("seed", range(20))
def test_scramble_then_reverse_inverse_solves(seed):
    rng = random.Random(seed)
    scramble = random_moves(rng, 30)
    state = apply_moves(SOLVED, scramble)
    assert Counter(state) == Counter(SOLVED)  # stickers are only permuted
    undo = [inverse(m) for m in reversed(scramble)]
    assert apply_moves(state, undo) == SOLVED
