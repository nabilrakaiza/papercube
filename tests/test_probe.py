"""Spec for papercube.probe. The torch tests are skipped if torch isn't installed."""

import numpy as np
import pytest

from papercube.cube import SOLVED, apply_moves, inverse
from papercube.probe import (
    N_COLOURS,
    N_STICKERS,
    collect_activations,
    fit_probe,
    majority_accuracy,
    probe_accuracy,
    states_along,
    step_positions,
)


def test_states_along():
    moves = ["R", "U'", "F2", "U"]
    start = apply_moves(SOLVED, [inverse(m) for m in reversed(moves)])
    states = states_along(start, moves, 4)
    assert len(states) == 5
    assert states[0] == start and states[4] == SOLVED
    for t in range(5):
        assert states[t] == apply_moves(start, moves[:t])


def test_states_along_stops_after_n_steps():
    states = states_along(SOLVED, ["R", "U", "F"], 2)
    assert states == [SOLVED, apply_moves(SOLVED, ["R"]), apply_moves(SOLVED, ["R", "U"])]


class CharTokenizer:
    """One token per character."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] for m in messages) + "|assistant|"


def test_step_positions_point_at_the_end_of_each_move():
    ids, pos = step_positions(CharTokenizer(), SOLVED, ["R", "U'", "F2", "U"], 3)
    text = "".join(map(chr, ids))
    assert len(pos) == 4
    assert text[: pos[0] + 1].endswith("<answer>")
    assert text[pos[0] + 1 : pos[1] + 1] == "R"
    assert text[pos[0] + 1 : pos[2] + 1] == "R U'"
    assert text[pos[0] + 1 : pos[3] + 1] == "R U' F2"


def test_majority_accuracy():
    train = np.zeros((5, N_STICKERS), dtype=int)
    test = np.zeros((2, N_STICKERS), dtype=int)
    test[1] = 3
    assert majority_accuracy(train, test) == 0.5


# --- need torch ------------------------------------------------------------------------


def test_collect_activations_picks_the_right_layer_example_and_token():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(1, 50, (4, 9))
    mask = torch.ones_like(ids)
    positions = torch.tensor([[0, 3], [2, 8], [5, 6], [1, 7]])
    with torch.no_grad():
        acts = collect_activations(model, ids, mask, positions)
        hidden = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    assert acts.shape == (4, 4, 2, 32)  # (3 layers + embeddings, examples, steps, hidden)
    for layer in range(4):
        for example in range(4):
            for step in range(2):
                want = hidden[layer][example, positions[example, step]]
                assert torch.allclose(acts[layer, example, step], want, atol=1e-5)


def linear_data(torch, n, d=64, seed=0):
    """Sticker colours that really are a linear function of X."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d, N_STICKERS * N_COLOURS, generator=torch.Generator().manual_seed(123))
    X = torch.randn(n, d, generator=g)
    return X, (X @ w).reshape(n, N_STICKERS, N_COLOURS).argmax(dim=-1)


def test_probe_learns_linear_data_and_generalises():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    X, Y = linear_data(torch, 4000)
    X_test, Y_test = linear_data(torch, 1000, seed=1)
    probe = fit_probe(X, Y)
    assert probe(X).shape == (4000, N_STICKERS * N_COLOURS)
    assert probe_accuracy(probe, X_test, Y_test) > 0.85


def test_probe_is_at_chance_on_noise():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    X, X_test = torch.randn(4000, 64), torch.randn(1000, 64)
    Y, Y_test = (torch.randint(0, N_COLOURS, (n, N_STICKERS)) for n in (4000, 1000))
    assert abs(probe_accuracy(fit_probe(X, Y), X_test, Y_test) - 1 / 6) < 0.03


def test_probe_accuracy_counts_stickers_and_respects_mask():
    torch = pytest.importorskip("torch")
    # A "probe" that always predicts colour 2 for every sticker.
    scores = torch.zeros(N_COLOURS)
    scores[2] = 1.0
    probe = lambda X: scores.repeat(len(X), N_STICKERS)  # noqa: E731
    X = torch.zeros(2, 5)
    Y = torch.full((2, N_STICKERS), 2)
    Y[1, :12] = 4  # 12 of 48 stickers wrong
    assert probe_accuracy(probe, X, Y) == pytest.approx(0.75)
    mask = torch.zeros(2, N_STICKERS, dtype=torch.bool)
    mask[1, :16] = True  # 16 stickers, the first 12 wrong
    assert probe_accuracy(probe, X, Y, mask) == pytest.approx(0.25)
