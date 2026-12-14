"""Train / val / test splits, path-disjoint in the style of Gupta et al. (EMNLP 2026 Findings).

Spec (enforced by tests/test_split.py, run with `pytest -m slow`):

Test set
- build_test_states(table, starts_per_depth, seed) -> set of states.
  starts_per_depth maps a depth to how many start states to sample at it, e.g. {11: 2644, 10: 3000}.
  With random.Random(seed): for each depth in ascending order, sample that many distinct starts
  from table.states_at(depth); follow one optimal solution from each (optimal_solution with
  the same rng); add the start and every state on the path except SOLVED.

Disjointness
- MIN_DISJOINT_DEPTH = 7. Training solutions must not pass through test states at this depth
  or deeper. Shallower layers are tiny (54 states at depth 2, 321 at depth 3, 1,847 at depth 4)
  and thousands of test paths cover nearly all of them, so blocking them leaves no training
  data at all. With 2,644 + 3,000 test starts, 7 drops about 1% of states; 2 drops all of them.
  Test states at every depth are still kept out of training as states.
- avoid_set(table, test_states) = the test states at distance >= MIN_DISJOINT_DEPTH.

Splits
- build_splits(table, test_states, val_size, seed) -> dict with keys
  "test", "val", "d1", "d2", "dropped", each a list of states:
    * "test":    the test states.
    * training candidates: every other unsolved state that has an optimal solution avoiding
      avoid_set(...). Shuffle them with random.Random(seed); the first val_size go to "val",
      the rest are split in half into "d1" (SFT) and "d2" (DPO / GRPO).
    * "dropped": unsolved non-test states with no such solution.
  Together the five lists contain every state except SOLVED, exactly once.

Hint: calling optimal_solution(avoid=...) for 3.6M states is too slow in pure Python. Instead,
go layer by layer from distance 1 upwards: a state has a clean route if it is not in the avoid
set (or is the start) and at least one optimal next state has a clean route.
"""

import random

from papercube.bfs import DistanceTable
from papercube.cube import MOVES, SOLVED, apply_move
from papercube.solve import optimal_solution

MIN_DISJOINT_DEPTH = 7  # see "Disjointness" above

State = tuple[int, ...]


def avoid_set(table: DistanceTable, test_states: set[State]) -> set[State]:
    """Test states that training solutions must not pass through."""
    return {s for s in test_states if table.distance(s) >= MIN_DISJOINT_DEPTH}


def build_test_states(
    table: DistanceTable, starts_per_depth: dict[int, int], seed: int
) -> set[State]:
    rng = random.Random(seed)
    test_states = set()

    for depth in sorted(starts_per_depth):
        starts = rng.sample(table.states_at(depth), starts_per_depth[depth])

        for start in starts:
            # Add the start and every state on one optimal path, but not SOLVED:
            # each state is added before the move out of it is applied.
            current = start
            for move in optimal_solution(table, start, rng=rng):
                test_states.add(current)
                current = apply_move(current, move)

    return test_states


def build_splits(
    table: DistanceTable, test_states: set[State], val_size: int, seed: int
) -> dict[str, list[State]]:
    avoid = avoid_set(table, test_states)

    # One pass over all states in BFS order (depth 1, 2, 3, ...), so a state's optimal
    # next states (one depth lower) are always labelled before the state itself.
    clean = {SOLVED}  # states with a route to solved that avoids every blocked state
    training_candidates = []
    dropped = []

    for state, distance in table.items():
        if distance == 0:
            continue

        # Step 1: is it clean? Not blocked, and at least one optimal next state is clean.
        is_clean = False
        if state not in avoid:
            for move in MOVES:
                next_state = apply_move(state, move)
                if next_state in clean and table.distance(next_state) == distance - 1:
                    is_clean = True
                    break
        if is_clean:
            clean.add(state)

        # Step 2: which list? Test states are already in the test split.
        if state in test_states:
            continue
        if is_clean:
            training_candidates.append(state)
        else:
            dropped.append(state)

    # Step 3: shuffle, then val first and the rest halved into D1 and D2.
    random.Random(seed).shuffle(training_candidates)
    val = training_candidates[:val_size]
    rest = training_candidates[val_size:]
    half = len(rest) // 2

    return {
        "test": sorted(test_states),
        "val": val,
        "d1": rest[:half],
        "d2": rest[half:],
        "dropped": dropped,
    }
