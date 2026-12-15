"""Turning cube states into LLM prompts, and model outputs back into moves.

Prompt layout (Qwen3 chat format, thinking disabled):
    system:    SYSTEM_PROMPT (conventions, allowed moves, answer format)
    user:      the state, one face per line, e.g. "F: g g o w"
    assistant: prefilled with ANSWER_PREFIX ("<answer>"); the model continues with
               the moves and closes the tag, e.g. "R U' F2</answer>"
"""

import re

from papercube.cube import MOVES  # noqa: F401  (documented in the prompt)

State = tuple[int, ...]

# Colour index (= home face in cube.py order F U R D L B) -> letter.
COLOURS = "gwryob"
FACES = "FURDLB"
ANSWER_PREFIX = "<answer>"
ANSWER_SUFFIX = "</answer>"

SYSTEM_PROMPT = """You solve a 2x2 Rubik's cube.

How the cube is written:
- Each sticker is one colour letter: w = white, y = yellow, g = green, b = blue, r = red, o = orange.
- Faces are listed in the order F (front), U (up), R (right), D (down), L (left), B (back).
- Each face lists its 4 stickers clockwise, starting top-left, as if you were looking straight at that face:
  1 2
  4 3
- "Top" of F, R, B, L is the edge touching U. Top of U is the edge touching B. Top of D is the edge touching F.
- Solved means every face is one colour: F green, U white, R red, D yellow, L orange, B blue.

Moves:
- Allowed moves (exactly these 9): U U' U2 R R' R2 F F' F2
- R turns the right face 90 degrees clockwise (looking at it), R' turns it counter-clockwise, R2 turns it 180 degrees. U and F work the same way.
- The down-back-left corner never moves.

Give the shortest move sequence that solves the cube, moves separated by spaces, inside <answer> </answer>. Output only the answer tags, nothing else."""


def state_to_text(state: State) -> str:
    """'F: g g o w\\nU: ...' : 6 lines, faces in F U R D L B order."""
    lines = []
    for k, face in enumerate(FACES):
        stickers = " ".join(COLOURS[c] for c in state[4 * k : 4 * k + 4])
        lines.append(f"{face}: {stickers}")
    return "\n".join(lines)


def text_to_state(text: str) -> State:
    """Inverse of state_to_text (handy for debugging and tests)."""
    state = []
    for line, face in zip(text.strip().splitlines(), FACES):
        label, stickers = line.split(":")
        if label.strip() != face:
            raise ValueError(f"expected face {face}, got {label!r}")
        state.extend(COLOURS.index(c) for c in stickers.split())
    if len(state) != 24:
        raise ValueError(f"expected 24 stickers, got {len(state)}")
    return tuple(state)


def build_messages(state: State) -> list[dict]:
    """System + user messages, ready for tokenizer.apply_chat_template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": state_to_text(state)},
    ]


def build_prompt(tokenizer, state: State) -> str:
    """Full prompt string: chat template with thinking off, assistant turn prefilled
    with ANSWER_PREFIX. Generation continues right after "<answer>"."""
    text = tokenizer.apply_chat_template(
        build_messages(state),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return text + ANSWER_PREFIX


def completion_text(moves: list[str]) -> str:
    """What the model should generate after the prefilled "<answer>" (SFT / DPO target)."""
    return " ".join(moves) + ANSWER_SUFFIX


_ANSWER_RE = re.compile(r"(?:<answer>)?(.*?)</answer>", re.DOTALL)


def parse_moves(output: str) -> list[str] | None:
    """Moves inside the answer tags, split on whitespace.

    Works with or without the opening tag (it is usually prefilled). Returns None if
    there is no closing tag (e.g. the model ran out of tokens). Invalid tokens such as
    "L" or "R3" are kept: the eval harness decides what counts as a valid move.
    """
    if ANSWER_PREFIX in output:
        output = output[output.index(ANSWER_PREFIX) + len(ANSWER_PREFIX) :]
    match = _ANSWER_RE.search(output)
    if match is None:
        return None
    return match.group(1).split()
