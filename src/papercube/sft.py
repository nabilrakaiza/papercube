"""Supervised fine-tuning helpers: picking training states, storing optimal targets,
tokenising prompt + answer, and the answer-only loss.

Data files (written by scripts/make_sft_data.py):
    data/sft/train.npz, data/sft/val.npz, each holding
    - states:    uint8 (N, 24)
    - distances: uint8 (N,)
    - moves:     int8  (N, MAX_MOVES), move indices into MOVES, padded with -1

One training example = prompt (build_prompt: chat template + "<answer>") followed by the
completion (completion_text: "R U' F2</answer>") and the tokenizer's EOS token
("<|im_end|>" for Qwen3). Only completion tokens count towards the loss.
"""

from pathlib import Path

import numpy as np

from papercube.cube import MOVES
from papercube.prompt import build_prompt, completion_text

State = tuple[int, ...]
MAX_MOVES = 11  # God's number for the 2x2 (half-turn metric)
IGNORE = -100  # label value that cross-entropy skips
_MOVE_ID = {m: i for i, m in enumerate(MOVES)}


# --- moves <-> fixed-width int arrays ---------------------------------------------


def encode_moves(moves: list[str]) -> np.ndarray:
    """["R", "U'"] -> int8 array of length MAX_MOVES, e.g. [3, 1, -1, ...]."""
    if len(moves) > MAX_MOVES:
        raise ValueError(f"{len(moves)} moves, max is {MAX_MOVES}")
    row = np.full(MAX_MOVES, -1, dtype=np.int8)
    row[: len(moves)] = [_MOVE_ID[m] for m in moves]
    return row


def decode_moves(row) -> list[str]:
    """Inverse of encode_moves (padding dropped)."""
    return [MOVES[int(i)] for i in row if i >= 0]


# --- picking states ---------------------------------------------------------------


def select_indices(
    distances: np.ndarray, n: int, keep_all_below: int, rng: np.random.Generator
) -> np.ndarray:
    """Indices (into distances) of n states to train on, in shuffled order.

    Spec (tests/test_sft.py):
    - every state with distance < keep_all_below is included
    - the rest of the n are a uniform random sample (no repeats) of the deeper states
    - raises ValueError if n is smaller than the number of shallow states, or larger
      than the whole pool
    - use rng (a numpy Generator) for all randomness, so a seed reproduces the selection

    Why: the pool is heavily skewed towards depth 8-10, so a plain uniform sample would
    contain very few shallow states; keeping all of them is free.
    """
    shallow = np.flatnonzero(distances < keep_all_below)
    deep = np.flatnonzero(distances >= keep_all_below)

    n_deep = n - len(shallow)
    if n_deep < 0:
        raise ValueError(f"n={n} is smaller than the {len(shallow)} shallow states")
    if n_deep > len(deep):
        raise ValueError(f"n={n} is larger than the pool of {len(distances)} states")

    sampled_deep = rng.choice(deep, size=n_deep, replace=False)
    return rng.permutation(np.concatenate([shallow, sampled_deep]))


def mix_indices(distances: np.ndarray, counts: dict[int, int], rng: np.random.Generator) -> np.ndarray:
    """Indices with exactly counts[d] states of each depth d, in shuffled order.

    Depths that don't have enough states are repeated as evenly as possible: asking for 25
    of 10 states gives every state twice and 5 of them a third time.
    """
    picked = []
    for depth, n in counts.items():
        pool = np.flatnonzero(distances == depth)
        if n and len(pool) == 0:
            raise ValueError(f"no states of depth {depth}")
        repeats, extra = divmod(n, len(pool)) if n else (0, 0)
        picked += [np.tile(pool, repeats), rng.choice(pool, size=extra, replace=False)]
    return rng.permutation(np.concatenate(picked))


# --- saving / loading ----------------------------------------------------------------


def save_sft(path: str | Path, states: np.ndarray, distances: np.ndarray, moves: np.ndarray) -> None:
    np.savez_compressed(
        path,
        states=states.astype(np.uint8),
        distances=distances.astype(np.uint8),
        moves=moves.astype(np.int8),
    )


def load_sft(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in ("states", "distances", "moves")}


# --- tokenising ------------------------------------------------------------------------


def tokenize_example(
    tok, state: State, moves: list[str], notation: str = "standard"
) -> tuple[list[int], list[int]]:
    """(input_ids, labels) for one training example.

    Spec (tests/test_sft.py):
    - the text is build_prompt(tok, state) followed by completion_text(moves) and
      tok.eos_token
    - labels are the same as input_ids on the completion (moves, "</answer>", EOS) and
      IGNORE on every prompt token, so only the answer is trained on
    - tokenise with add_special_tokens=False

    Think about: should the prompt and the completion be tokenised together or
    separately? Compare with what the model sees at inference time (build_prompt, then
    generate).
    """
    prompt_str = build_prompt(tok, state, notation)
    answer_str = completion_text(moves, notation) + tok.eos_token
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer_str, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids
    labels = [IGNORE] * len(prompt_ids) + answer_ids
    return input_ids, labels


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    """Turn a list of (input_ids, labels) of different lengths into one batch.

    Returns a dict of torch.long tensors, all of shape (batch, longest example):
    - input_ids:      padded on the right with pad_id
    - labels:         padded with IGNORE
    - attention_mask: 1 on real tokens, 0 on padding
    """
    import torch  # here, not at the top, so the rest of the file works without torch

    longest = max(len(ids) for ids, _ in batch)

    input_ids, labels, attention_mask = [], [], []
    for ids, labs in batch:
        n_pad = longest - len(ids)
        input_ids.append(ids + [pad_id] * n_pad)
        labels.append(labs + [IGNORE] * n_pad)
        attention_mask.append([1] * len(ids) + [0] * n_pad)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


# --- loss ---------------------------------------------------------------------------------


def completion_loss(model, batch: dict):
    """Mean cross-entropy over the completion tokens of a batch (a scalar tensor).

    Same value as Hugging Face's own model(**batch).loss, but only computes logits for the
    last few positions. The prompt is ~325 tokens and Qwen's vocabulary is ~152k, so full
    logits would be a (batch x ~345 x 152k) tensor, almost all of it for prompt positions
    the loss ignores.
    """
    import torch.nn.functional as F

    labels = batch["labels"]

    # Earliest answer token in the batch. The logits at position t predict token t + 1, so
    # we need the logits from one position before it, up to the end.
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

    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=IGNORE)
