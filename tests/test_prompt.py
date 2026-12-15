"""Spec for papercube.prompt (fast, no model or tokenizer download needed)."""

import random

import pytest

from papercube.cube import MOVES, SOLVED, apply_move, apply_moves
from papercube.prompt import (
    ANSWER_PREFIX,
    COLOURS,
    SYSTEM_PROMPT,
    build_messages,
    build_prompt,
    completion_text,
    parse_moves,
    state_to_text,
    text_to_state,
)


def test_solved_state_text():
    assert state_to_text(SOLVED) == (
        "F: g g g g\nU: w w w w\nR: r r r r\nD: y y y y\nL: o o o o\nB: b b b b"
    )


def test_colour_letters_are_distinct_lowercase():
    assert len(set(COLOURS)) == 6 and COLOURS.islower()


def test_u_turn_brings_right_face_colours_to_front():
    # U turns the top layer clockwise seen from above: R's top row moves to F's top row.
    assert state_to_text(apply_move(SOLVED, "U")).splitlines()[0] == "F: r r g g"


@pytest.mark.parametrize("seed", range(20))
def test_text_roundtrip(seed):
    rng = random.Random(seed)
    state = apply_moves(SOLVED, [rng.choice(MOVES) for _ in range(20)])
    assert text_to_state(state_to_text(state)) == state


def test_text_to_state_rejects_bad_input():
    with pytest.raises(ValueError):
        text_to_state("F: g g g")


def test_build_messages():
    msgs = build_messages(SOLVED)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[1]["content"] == state_to_text(SOLVED)


def test_system_prompt_mentions_format_and_moves():
    for needle in ("<answer>", "clockwise", "U U' U2 R R' R2 F F' F2"):
        assert needle in SYSTEM_PROMPT


def test_system_prompt_has_no_placeholder_moves():
    # The zero-shot model copied a placeholder ("X2") from an earlier version of the prompt.
    assert "X2" not in SYSTEM_PROMPT and "X'" not in SYSTEM_PROMPT


class FakeTokenizer:
    def __init__(self):
        self.kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.kwargs = kwargs
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def test_build_prompt_disables_thinking_and_prefills_answer():
    tok = FakeTokenizer()
    prompt = build_prompt(tok, SOLVED)
    assert tok.kwargs["enable_thinking"] is False
    assert tok.kwargs["add_generation_prompt"] is True
    assert tok.kwargs["tokenize"] is False
    assert prompt.endswith("<assistant>" + ANSWER_PREFIX)


@pytest.mark.parametrize(
    "output, expected",
    [
        ("R U' F2</answer>", ["R", "U'", "F2"]),                # prefilled: no opening tag
        ("<answer>R U</answer>", ["R", "U"]),
        ("sure! <answer> R  U2 \n F </answer> done", ["R", "U2", "F"]),
        ("</answer>", []),                                       # empty answer
        ("L R3 U</answer>", ["L", "R3", "U"]),                   # invalid tokens are kept
        ("R U F", None),                                         # never closed
        ("<answer>R U", None),
    ],
)
def test_parse_moves(output, expected):
    assert parse_moves(output) == expected


def test_completion_roundtrip():
    moves = ["R", "U'", "F2", "U"]
    assert parse_moves(completion_text(moves)) == moves
    assert parse_moves(ANSWER_PREFIX + completion_text(moves)) == moves
