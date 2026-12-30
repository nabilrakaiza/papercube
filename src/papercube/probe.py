"""Linear probes: does the model keep track of the cube inside its activations?

The model reads a cube and then its solution, move by move. After each move we take its
hidden activations (at every layer) and train a linear classifier to read the colours of
all 24 stickers from them. If a *linear* classifier can do it, the current cube state is
written in the activations in a simple form.

Step t = after t moves. Step 0 = the end of the prompt, before any move.

What to compare a probe's accuracy with (scripts/probe.py prints all of these):
- majority: always guess the most common colour of each sticker.
- stale: guess the colours from the prompt, as if no move had been made. A move changes at
  most 12 of the 24 stickers, so this is high for small t without tracking anything.
- the same probe on the original Qwen, which was never trained on cubes.
The most telling number is the accuracy on *changed* stickers (colour differs from the
prompt), where "stale" scores 0 by definition.
"""

import numpy as np

from papercube.cube import apply_move  # noqa: F401  (for states_along)
from papercube.prompt import build_prompt, completion_text

State = tuple[int, ...]
N_STICKERS = 24
N_COLOURS = 6


# --- the core: yours to write ------------------------------------------------------


def states_along(state: State, moves: list[str], n_steps: int) -> list[State]:
    """The cube after 0, 1, ..., n_steps moves: a list of n_steps + 1 states.

    The first one is state itself, the next is after moves[0], and so on. These are the
    right answers for the probe.
    """
    raise NotImplementedError


def collect_activations(model, input_ids, attention_mask, positions):
    """The model's hidden activations at chosen tokens, for every layer.

    Inputs (tensors): input_ids and attention_mask are (batch, length). positions is
    (batch, steps): positions[i, t] is the token index to look at in example i, step t.
    Returns a tensor (n_layers + 1, batch, steps, hidden_size).

    Hints:
    - model(..., output_hidden_states=True).hidden_states is a tuple with one
      (batch, length, hidden_size) tensor per layer. Entry 0 is the token embeddings,
      before any layer, which is why there are n_layers + 1.
    - Also pass logits_to_keep=1 and use_cache=False. We don't need the logits, and the
      full ones would fill the GPU.
    - torch.stack turns the tuple into one tensor. Then pick positions[i] from example i,
      for every layer at once (look up "advanced indexing").
    """
    raise NotImplementedError


def fit_probe(X, Y, n_iters: int = 300, lr: float = 1e-2, weight_decay: float = 1e-3):
    """Train a linear classifier that reads all 24 sticker colours from X.

    X is (n, hidden_size) floats, already standardised. Y is (n, 24) with colours 0..5.
    Returns a torch.nn.Linear with 24 * 6 outputs: 6 scores for each sticker.

    It's the same loop as train() in scripts/train_sft.py, but simpler: no batches, just
    all of X at once, n_iters times, with AdamW and cross-entropy. Think about how to
    reshape the outputs and Y so that every sticker counts as one 6-way question.
    Create the layer on the same device as X.
    """
    raise NotImplementedError


def probe_accuracy(probe, X, Y, mask=None) -> float:
    """Fraction of stickers where the probe's highest-scoring colour is the right one.

    If mask (bool, same shape as Y) is given, only count the stickers where it is True.
    """
    raise NotImplementedError


# --- plumbing -------------------------------------------------------------------------


def step_positions(
    tok, state: State, moves: list[str], n_steps: int, notation: str = "standard"
) -> tuple[list[int], list[int]]:
    """(input_ids, positions) for one example.

    input_ids is the prompt followed by the answer. positions[t] is the index of the last
    token of move t (positions[0]: the last prompt token), i.e. the point where the model
    has read t moves and is about to write the next one.

    Standard notation has a catch: after "U" the model can't know yet whether a "'" or "2"
    follows, so for plain turns the state is not settled at that token. With one letter
    per move it always is.
    """
    if n_steps >= len(moves):
        raise ValueError(f"n_steps={n_steps} needs a solution longer than {len(moves)} moves")

    def ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    prompt_ids = ids(build_prompt(tok, state, notation))
    answer_ids = ids(completion_text(moves, notation))
    positions = [len(prompt_ids) - 1]
    for t in range(1, n_steps + 1):
        text = completion_text(moves[:t], notation).removesuffix("</answer>")
        prefix = ids(text)
        assert answer_ids[: len(prefix)] == prefix, "move boundary falls inside a token"
        positions.append(len(prompt_ids) + len(prefix) - 1)
    return prompt_ids + answer_ids, positions


def standardize(train, test):
    """Scale every feature to mean 0, std 1, using the training set's statistics."""
    mean, std = train.mean(dim=0), train.std(dim=0).clamp_min(1e-6)
    return (train - mean) / std, (test - mean) / std


def majority_accuracy(Y_train: np.ndarray, Y_test: np.ndarray, mask=None) -> float:
    """Accuracy of always guessing each sticker's most common training colour."""
    guess = np.array([np.bincount(Y_train[:, i], minlength=N_COLOURS).argmax() for i in range(N_STICKERS)])
    correct = Y_test == guess
    return float(correct[mask].mean() if mask is not None else correct.mean())
