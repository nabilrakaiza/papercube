"""Turning cube states into LLM prompts, and model outputs back into moves.

Prompt layout (Qwen3 chat format, thinking disabled):
    system:    SYSTEM_PROMPT (conventions, allowed moves, answer format)
    user:      the state, one face per line, e.g. "F: g g o w"
    assistant: prefilled with ANSWER_PREFIX ("<answer>"); the model continues with
               the moves and closes the tag, e.g. "R U' F2</answer>"

Moves can be spelled in two ways (the `notation` argument):
    "standard"  R U' F2   the usual notation; Qwen splits U' and F2 into two tokens each
    "letters"   K I S     one letter per move, so every move is exactly one token
Only the text the model reads and writes changes. Everywhere else in the code, moves are
always in standard notation.
"""

import re

from papercube.cube import MOVES

State = tuple[int, ...]

# Colour index (= home face in cube.py order F U R D L B) -> letter.
COLOURS = "gwryob"
FACES = "FURDLB"
ANSWER_PREFIX = "<answer>"
ANSWER_SUFFIX = "</answer>"

NOTATIONS = ("standard", "letters")
# One letter per move. Avoids the face labels (F U R D L B) and the colour letters.
MOVE_TO_LETTER = dict(zip(MOVES, "HIJKMNPQS"))
LETTER_TO_MOVE = {letter: move for move, letter in MOVE_TO_LETTER.items()}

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

_STANDARD_MOVES = """Moves:
- Allowed moves (exactly these 9): U U' U2 R R' R2 F F' F2
- R turns the right face 90 degrees clockwise (looking at it), R' turns it counter-clockwise, R2 turns it 180 degrees. U and F work the same way.
"""

_LETTER_MOVES = """Moves:
- Allowed moves (exactly these 9): H I J K M N P Q S
- H, I, J turn the up face: H 90 degrees clockwise (looking at it), I counter-clockwise, J 180 degrees. K, M, N turn the right face and P, Q, S the front face the same way.
"""

# Same prompt, only the moves section is swapped.
SYSTEM_PROMPTS = {
    "standard": SYSTEM_PROMPT,
    "letters": SYSTEM_PROMPT.replace(_STANDARD_MOVES, _LETTER_MOVES),
}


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


def build_messages(state: State, notation: str = "standard") -> list[dict]:
    """System + user messages, ready for tokenizer.apply_chat_template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[notation]},
        {"role": "user", "content": state_to_text(state)},
    ]


def build_prompt(tokenizer, state: State, notation: str = "standard") -> str:
    """Full prompt string: chat template with thinking off, assistant turn prefilled
    with ANSWER_PREFIX. Generation continues right after "<answer>"."""
    text = tokenizer.apply_chat_template(
        build_messages(state, notation),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return text + ANSWER_PREFIX


def completion_text(moves: list[str], notation: str = "standard") -> str:
    """What the model should generate after the prefilled "<answer>" (SFT / DPO target)."""
    if notation == "letters":
        moves = [MOVE_TO_LETTER[m] for m in moves]
    return " ".join(moves) + ANSWER_SUFFIX


_ANSWER_RE = re.compile(r"(?:<answer>)?(.*?)</answer>", re.DOTALL)


def parse_moves(output: str, notation: str = "standard") -> list[str] | None:
    """Moves inside the answer tags, split on whitespace, in standard notation.

    Works with or without the opening tag (it is usually prefilled). Returns None if
    there is no closing tag (e.g. the model ran out of tokens). Invalid tokens such as
    "L" or "R3" are kept: the eval harness decides what counts as a valid move.

    With notation="letters", letters are translated back to moves. Anything else gets a
    "?" in front, so that a stray "U" or "R2" is not mistaken for a valid move.
    """
    if ANSWER_PREFIX in output:
        output = output[output.index(ANSWER_PREFIX) + len(ANSWER_PREFIX) :]
    match = _ANSWER_RE.search(output)
    if match is None:
        return None
    tokens = match.group(1).split()
    if notation == "letters":
        tokens = [LETTER_TO_MOVE.get(t, "?" + t) for t in tokens]
    return tokens
