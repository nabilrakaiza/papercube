"""2x2 Rubik's cube: state representation and moves.

Spec (enforced by tests/test_cube.py):

- A state is a tuple of 24 ints in 0..5: one colour per sticker (6 faces x 4 stickers).
  Pick any sticker order you like, but keep it fixed and document it here.
- Only U, R and F faces turn. That keeps the down-back-left (DBL) corner fixed, so every
  cube position has exactly one representation and the solved state is unique.
  (D, L, B turns are the same as U, R, F turns up to a whole-cube rotation.)
- MOVES uses Singmaster notation: "X" = 90 degrees clockwise looking at face X,
  "X'" = counter-clockwise, "X2" = 180 degrees.
- Functions return new tuples and never modify their input.
- apply_move raises ValueError for anything not in MOVES.

Hint: one clean way to build the moves is to give each sticker a 3D position and normal
vector, rotate the stickers in the turning layer, and read off the resulting permutation.
"""

MOVES: list[str] = ["U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"]

# TODO: the solved state, 24 ints, 4 stickers of each colour 0..5.
SOLVED: tuple[int, ...] = ()


def apply_move(state: tuple[int, ...], move: str) -> tuple[int, ...]:
    """Return the state after applying one move."""
    raise NotImplementedError


def apply_moves(state: tuple[int, ...], moves: list[str]) -> tuple[int, ...]:
    """Return the state after applying moves in order (empty list = unchanged)."""
    raise NotImplementedError


def is_solved(state: tuple[int, ...]) -> bool:
    """True if state is the solved state."""
    raise NotImplementedError


def inverse(move: str) -> str:
    """The move that undoes move, e.g. "R" -> "R'", "R2" -> "R2"."""
    raise NotImplementedError
