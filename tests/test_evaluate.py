"""Spec for papercube.evaluate (fast: a tiny BFS over states within 4 moves of solved)."""

from collections import deque

import pytest

from papercube.cube import MOVES, SOLVED, apply_move, apply_moves, inverse
from papercube.evaluate import format_table, score, summarize


class SmallTable:
    """Distances for every state within MAX_D moves of solved."""

    MAX_D = 4

    def __init__(self):
        self._dist = {SOLVED: 0}
        queue = deque([SOLVED])
        while queue:
            s = queue.popleft()
            if self._dist[s] == self.MAX_D:
                continue
            for m in MOVES:
                t = apply_move(s, m)
                if t not in self._dist:
                    self._dist[t] = self._dist[s] + 1
                    queue.append(t)

    def distance(self, state):
        d = self._dist.get(tuple(state))
        if d is None:
            raise KeyError("state outside the small table")
        return d


@pytest.fixture(scope="module")
def table():
    return SmallTable()


def scrambled(moves):
    return apply_moves(SOLVED, moves)


def test_optimal_solution(table):
    state = scrambled(["R", "U"])
    r = score(table, state, ["U'", "R'"])
    assert r["depth"] == 2 and r["solved"] and r["valid"] and r["parsed"]
    assert r["gap"] == 0 and r["final_distance"] == 0 and r["progress"] == 2


def test_suboptimal_solution(table):
    state = scrambled(["R"])
    r = score(table, state, ["R", "R", "R"])  # R R R == R'
    assert r["solved"] and r["gap"] == 2 and r["length"] == 3


def test_wrong_but_valid(table):
    state = scrambled(["R", "U"])
    r = score(table, state, ["U"])
    assert r["valid"] and not r["solved"] and r["gap"] is None
    assert r["final_distance"] == table.distance(apply_move(state, "U"))
    assert r["progress"] == r["depth"] - r["final_distance"]


def test_invalid_move_counts_as_unsolved(table):
    state = scrambled(["R"])
    r = score(table, state, ["L", "R'"])
    assert r["parsed"] and not r["valid"] and not r["solved"]
    assert r["n_invalid"] == 1 and r["final_distance"] is None


def test_unparsed(table):
    r = score(table, scrambled(["F"]), None)
    assert not r["parsed"] and not r["valid"] and not r["solved"] and r["length"] == 0


def test_empty_answer_on_unsolved_state(table):
    r = score(table, scrambled(["F"]), [])
    assert r["valid"] and not r["solved"] and r["progress"] == 0


def test_summarize(table):
    a = scrambled(["R"])
    b = scrambled(["R", "U"])
    records = [
        score(table, a, [inverse("R")]),          # depth 1, solved optimally
        score(table, a, None),                    # depth 1, unparsed
        score(table, b, ["U'", "R'"]),            # depth 2, solved optimally
        score(table, b, ["U", "U", "U", "R'"]),   # depth 2, solved with gap 2
    ]
    s = summarize(records)
    assert set(s) == {"1", "2", "all"}
    assert s["1"]["n"] == 2 and s["1"]["solve_rate"] == 0.5 and s["1"]["parse_rate"] == 0.5
    assert s["2"]["solve_rate"] == 1.0 and s["2"]["optimal_rate"] == 0.5 and s["2"]["mean_gap"] == 1.0
    assert s["all"]["n"] == 4 and s["all"]["solve_rate"] == 0.75
    text = format_table(s)
    assert "solved" in text and len(text.splitlines()) == 4
