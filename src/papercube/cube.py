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

# Sticker order (standard cube net):
#   indices  0-3  front (F)    colour 0
#            4-7  up (U)       colour 1
#            8-11 right (R)    colour 2
#           12-15 down (D)     colour 3
#           16-19 left (L)     colour 4
#           20-23 back (B)     colour 5
# Within each face, stickers go clockwise from top-left (TL, TR, BR, BL), looking straight
# at that face from outside. "Top" of F, R, B, L is the edge touching U; top of U is the edge
# touching B; top of D is the edge touching F.
# Picture: docs/sticker_layout.svg (also drawn in README.md).
SOLVED: tuple[int, ...] = tuple(i // 4 for i in range(24))

U_MOVE = (8, 9, 2, 3,       # front
          7, 4, 5, 6,       # up
          20, 21, 10, 11,   # right
          12, 13, 14, 15,   # down
          0, 1, 18, 19,     # left
          16, 17, 22, 23)   # back

R_MOVE = (0, 13, 14, 3,     # front
          4, 1, 2, 7,       # up
          11, 8, 9, 10,     # right
          12, 23, 20, 15,   # down
          16, 17, 18, 19,   # left
          6, 21, 22, 5)     # back

F_MOVE = (3, 0, 1, 2,       # front
          4, 5, 17, 18,     # up
          7, 9, 10, 6,      # right
          11, 8, 14, 15,    # down
          16, 12, 13, 19,   # left
          20, 21, 22, 23)   # back


def _compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    """Permutation for applying p, then q (state[i] -> state[p[q[i]]])."""
    return tuple(p[i] for i in q)


# All 9 moves as permutations: X2 = X twice, X' = X three times.
PERMS: dict[str, tuple[int, ...]] = {}
for _face, _perm in (("U", U_MOVE), ("R", R_MOVE), ("F", F_MOVE)):
    PERMS[_face] = _perm
    PERMS[_face + "2"] = _compose(_perm, _perm)
    PERMS[_face + "'"] = _compose(_perm, _compose(_perm, _perm))


def apply_move(state: tuple[int, ...], move: str) -> tuple[int, ...]:
    """Return the state after applying one move."""
    if move not in PERMS:
        raise ValueError(f"invalid move: {move!r}")
    perm = PERMS[move]
    return tuple(state[i] for i in perm)


def apply_moves(state: tuple[int, ...], moves: list[str]) -> tuple[int, ...]:
    """Return the state after applying moves in order (empty list = unchanged)."""
    for move in moves:
        state = apply_move(state, move)

    return state


def is_solved(state: tuple[int, ...]) -> bool:
    """True if state is the solved state."""
    return state == SOLVED


def inverse(move: str) -> str:
    """The move that undoes move, e.g. "R" -> "R'", "R2" -> "R2"."""
    if move.endswith("2"):
        return move
    if move.endswith("'"):
        return move[:-1]
    return move + "'"
