"""Scoring model answers against the BFS table, and summarising scores per depth.

score() looks at one answer; summarize() aggregates many by optimal depth.
"""

from collections import defaultdict

from papercube.bfs import DistanceTable
from papercube.cube import MOVES, apply_move
from papercube.solve import optimal_moves

State = tuple[int, ...]
_VALID = set(MOVES)


def score(table: DistanceTable, state: State, moves: list[str] | None) -> dict:
    """Score one answer for one state.

    moves is parse_moves(...)'s output: None means the answer couldn't be parsed.
    An answer with any invalid move (e.g. "L" or "R3") counts as unsolved, and the
    moves are not applied. Keys:
        depth           optimal distance of the start state
        parsed          answer had a closed <answer> tag
        valid           parsed and every move is one of the 9 allowed moves
        n_invalid       number of invalid move tokens
        length          number of moves in the answer
        solved          valid and the moves solve the cube
        gap             length - depth if solved (0 = optimal), else None
        final_distance  distance to solved after the moves (None if not valid)
        progress        depth - final_distance: how much closer it got (None if not valid)
    """
    depth = table.distance(state)
    result = {
        "depth": depth,
        "parsed": moves is not None,
        "valid": False,
        "n_invalid": 0,
        "length": 0 if moves is None else len(moves),
        "solved": False,
        "gap": None,
        "final_distance": None,
        "progress": None,
    }
    if moves is None:
        return result

    result["n_invalid"] = sum(m not in _VALID for m in moves)
    if result["n_invalid"]:
        return result

    result["valid"] = True
    for m in moves:
        state = apply_move(state, m)
    final = table.distance(state)
    result["final_distance"] = final
    result["progress"] = depth - final
    if final == 0:
        result["solved"] = True
        result["gap"] = len(moves) - depth
    return result


def summarize(records: list[dict]) -> dict[str, dict]:
    """Per-depth metrics plus an "all" row. Each row has:
    n, solve_rate, valid_rate, parse_rate, optimal_rate (solved with gap 0, out of all),
    mean_gap (over solved), mean_progress (over valid)."""
    groups = defaultdict(list)
    for r in records:
        groups[r["depth"]].append(r)
    rows = {str(d): _row(groups[d]) for d in sorted(groups)}
    rows["all"] = _row(records)
    return rows


def _row(rs: list[dict]) -> dict:
    n = len(rs)
    solved = [r for r in rs if r["solved"]]
    valid = [r for r in rs if r["valid"]]

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    return {
        "n": n,
        "solve_rate": len(solved) / n if n else None,
        "valid_rate": len(valid) / n if n else None,
        "parse_rate": sum(r["parsed"] for r in rs) / n if n else None,
        "optimal_rate": sum(r["gap"] == 0 for r in solved) / n if n else None,
        "mean_gap": mean([r["gap"] for r in solved]),
        "mean_progress": mean([r["progress"] for r in valid]),
    }


def format_table(summary: dict[str, dict]) -> str:
    """Plain-text table of summarize() output, one row per depth."""
    def pct(x):
        return "   -" if x is None else f"{100 * x:5.1f}%"

    def num(x):
        return "   -" if x is None else f"{x:5.2f}"

    lines = [f"{'depth':>5} {'n':>6} {'solved':>7} {'optimal':>8} {'valid':>7} "
             f"{'parsed':>7} {'gap':>6} {'progress':>9}"]
    for depth, r in summary.items():
        lines.append(
            f"{depth:>5} {r['n']:>6} {pct(r['solve_rate']):>7} {pct(r['optimal_rate']):>8} "
            f"{pct(r['valid_rate']):>7} {pct(r['parse_rate']):>7} {num(r['mean_gap']):>6} "
            f"{num(r['mean_progress']):>9}"
        )
    return "\n".join(lines)


# --- single moves and one-move-at-a-time solving (scripts/eval_sft.py) ------------------


def score_next_move(table: DistanceTable, state: State, move: str | None) -> dict:
    """Is move a good next move in this state? Any optimal move counts, not just the one in
    our training answer. chance is the score of picking one of the 9 moves at random."""
    good = optimal_moves(table, state)
    return {
        "to_go": table.distance(state),
        "valid": move in _VALID,
        "optimal": move in good,
        "chance": len(good) / len(MOVES),
    }


def closed_loop(table: DistanceTable, states: list[State], next_moves, max_steps: int) -> list[dict]:
    """Solve cubes one move at a time, showing the player the new cube after every move.

    next_moves takes a list of states and returns one move for each (None or an invalid
    move ends that attempt). Returns one record per state:
        depth     optimal distance at the start
        solved    reached the solved cube within max_steps moves
        optimal   solved in exactly depth moves
        n_moves   moves made
        closest   smallest distance to solved it ever reached
    """
    current = list(states)
    records = []
    for s in states:
        d = table.distance(s)
        records.append({"depth": d, "solved": d == 0, "optimal": d == 0, "n_moves": 0, "closest": d})
    active = [i for i, r in enumerate(records) if not r["solved"]]
    for _ in range(max_steps):
        if not active:
            break
        moves = next_moves([current[i] for i in active])
        still = []
        for i, move in zip(active, moves):
            if move not in _VALID:
                continue
            r = records[i]
            current[i] = apply_move(current[i], move)
            r["n_moves"] += 1
            distance = table.distance(current[i])
            r["closest"] = min(r["closest"], distance)
            if distance == 0:
                r["solved"] = True
                r["optimal"] = r["n_moves"] == r["depth"]
            else:
                still.append(i)
        active = still
    return records
