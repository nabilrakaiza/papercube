"""DPO: picking (good answer, bad answer) pairs, and the loss.

The pairs come from the model itself. scripts/sample_answers.py lets the SFT model write
many answers per d2 cube, scripts/make_pairs.py turns them into pairs:
    good  an answer that solves the cube (any length, the same signal as the sparse reward)
    bad   a valid answer that doesn't

You write answer_logprobs (GRPO will reuse it) and dpo_loss. Tests: tests/test_dpo.py.
They need torch, so run them on NSCC or Colab: python -m pytest tests/test_dpo.py
"""

from pathlib import Path

import numpy as np

from papercube.cube import MOVES
from papercube.sft import IGNORE, mix_indices  # noqa: F401  (IGNORE: for answer_logprobs)

N_PROBE_CUBES = 50_000  # the last cubes of d2 are only for probing, never train on them
MAX_STORED = 16  # longest answer we store, in moves
UNUSABLE, FAILED, SOLVED_IT = 0, 1, 2  # status of a sampled answer
_MOVE_ID = {m: i for i, m in enumerate(MOVES)}


# --- the core: yours to write ------------------------------------------------------


def answer_logprobs(model, batch: dict):
    """Log-probability of every answer token under the model.

    batch comes from sft.collate. B = answers in the batch, L = longest example:
        input_ids       (B, L)
        attention_mask  (B, L)
        labels          (B, L)   the token ids on the answer, IGNORE (-100) elsewhere

    Returns a float tensor (B, T), where T covers the answer part of the batch. Entry [i, t]
    is the logprob of the token that was written there, or 0 where labels is IGNORE
    (prompt and padding). So .sum(dim=1) gives one number per answer, which is what
    dpo_loss needs. GRPO will use the separate tokens.

    Steps, V = vocabulary size (151,936):
    1. logits for the answer part only     (B, T, V)   same first lines as completion_loss
       and the labels they predict         (B, T)      in sft.py, including the shift by one
    2. logits -> logprobs                  (B, T, V)   torch.log_softmax. Call .float() on the
                                                       logits first, bf16 is too coarse here
    3. pick the written token's logprob    (B, T)      .gather, then .squeeze
    4. set the IGNORE positions to 0       (B, T)

    Careful: gather crashes on -100, because that isn't a valid index. What could you put
    there instead, given that step 4 wipes those positions anyway?
    """
    import torch
    
    labels = batch["labels"]
    is_answer = labels != IGNORE
    first = is_answer.any(dim=0).int().argmax().item()
    keep = labels.shape[1] - first + 1

    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        logits_to_keep=keep,
    ).logits

    logits = logits[:, :-1]  # the last position has no next token to predict
    labels = labels[:, first:]  # the tokens those logits predict
    not_answer = labels == IGNORE  # padding, made after the cut so it's (B, T) too

    logits = logits.float()

    logprobs = torch.log_softmax(logits, dim=-1)

    safe_labels = labels.masked_fill(not_answer, 0)  # gather can't look up -100
    index = safe_labels.unsqueeze(-1)
    picked = logprobs.gather(-1, index)
    result = picked.squeeze(-1)

    return result.masked_fill(not_answer, 0.0)


def dpo_loss(policy_good, policy_bad, base_good, base_bad, beta: float = 0.1):
    """The DPO loss, averaged over the batch (a scalar tensor).

    All four inputs have shape (B,): the summed logprob of each answer. "policy" is the
    model being trained, "base" is the frozen SFT model it started from.

    Two checks you can do in your head: what is the loss when policy equals base? And which
    way should it move if policy_good goes up?

    Use torch.nn.functional.logsigmoid, not log(sigmoid(x)), which breaks for very negative x.
    """
    import torch.nn.functional as F
    pol_logratio = policy_good - policy_bad
    base_logratio = base_good - base_bad

    logits = pol_logratio - base_logratio
    loss = -F.logsigmoid(beta * logits)

    return loss.mean()


# --- plumbing: cubes -------------------------------------------------------------------


def pick_cubes(distances: np.ndarray, counts: dict[int, int | None], rng: np.random.Generator) -> np.ndarray:
    """Indices into d2: counts[d] cubes of depth d (None = all of them), shuffled.

    Never picks from the cubes reserved for probing, and never picks a cube twice.
    """
    usable = distances[: len(distances) - N_PROBE_CUBES]
    available = {d: int((usable == d).sum()) for d in counts}
    wanted = {d: available[d] if n is None else n for d, n in counts.items()}
    for d, n in wanted.items():
        if n > available[d]:
            raise ValueError(f"asked for {n} cubes of depth {d}, only {available[d]} available")
    return mix_indices(usable, wanted, rng)


# --- plumbing: answers and pairs ---------------------------------------------------------


def encode_answer(moves: list[str]) -> np.ndarray:
    """Like sft.encode_moves, but with room for answers that are longer than optimal."""
    row = np.full(MAX_STORED, -1, dtype=np.int8)
    row[: len(moves)] = [_MOVE_ID[m] for m in moves]
    return row


def answer_status(result: dict) -> int:
    """UNUSABLE, FAILED or SOLVED_IT, from evaluate.score's output."""
    if not result["valid"] or result["length"] > MAX_STORED:
        return UNUSABLE
    return SOLVED_IT if result["solved"] else FAILED


def pick_pairs(samples: dict[str, np.ndarray], max_per_cube: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Turn samples into pairs. Cubes without both a good and a bad answer are skipped.

    samples has states (N, 24), distances (N,), moves (N, K, MAX_STORED), status (N, K).
    Answers are drawn at random, so one the model writes often is more likely to be picked,
    but the same pair never appears twice. Returns, for P pairs:
        states (P, 24), distances (P,), good (P, MAX_STORED), bad (P, MAX_STORED)
        cube (P,)   which cube of samples it came from, to split train / val by cube
    """
    cube, good, bad = [], [], []
    for i, (moves, status) in enumerate(zip(samples["moves"], samples["status"])):
        order = rng.permutation(len(status))
        g = _distinct(moves[[j for j in order if status[j] == SOLVED_IT]])
        b = _distinct(moves[[j for j in order if status[j] == FAILED]])
        if not g or not b:
            continue
        for k in range(min(max_per_cube, max(len(g), len(b)))):
            cube.append(i)
            good.append(g[k % len(g)])
            bad.append(b[k % len(b)])
    cube = np.array(cube, dtype=np.int64)
    return {
        "states": samples["states"][cube],
        "distances": samples["distances"][cube],
        "good": np.array(good, dtype=np.int8).reshape(-1, MAX_STORED),
        "bad": np.array(bad, dtype=np.int8).reshape(-1, MAX_STORED),
        "cube": cube,
    }


def _distinct(rows: np.ndarray) -> list[np.ndarray]:
    """The different rows, in order of first appearance."""
    seen = {}
    for row in rows:
        seen.setdefault(row.tobytes(), row)
    return list(seen.values())


def first_difference(good: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """For each pair, the index of the first move where the two answers differ.

    Everything before it cancels out in the DPO loss, so this is where learning starts.
    """
    return (good != bad).argmax(axis=1)


def split_pairs(cube: np.ndarray, n_val: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(train, val) indices, with about n_val pairs in val.

    All pairs of one cube go to the same side, otherwise val would contain cubes that
    training has already seen.
    """
    cubes, sizes = np.unique(cube, return_counts=True)
    order = rng.permutation(len(cubes))
    n_cubes = int(np.searchsorted(np.cumsum(sizes[order]), n_val)) + 1 if n_val else 0
    in_val = np.isin(cube, cubes[order[:n_cubes]])
    return np.flatnonzero(~in_val), np.flatnonzero(in_val)


def load_samples(folder: str | Path) -> dict[str, np.ndarray]:
    """All finished parts written by scripts/sample_answers.py, joined together."""
    paths = sorted(Path(folder).glob("part_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no part_*.npz in {folder}")
    parts = []
    for path in paths:
        with np.load(path) as f:
            parts.append({k: f[k] for k in ("states", "distances", "moves", "status")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
