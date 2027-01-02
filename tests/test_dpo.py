"""Spec for papercube.dpo. The torch tests are skipped if torch isn't installed."""

import math

import numpy as np
import pytest

from papercube.dpo import (
    FAILED,
    MAX_STORED,
    N_PROBE_CUBES,
    SOLVED_IT,
    UNUSABLE,
    answer_logprobs,
    answer_status,
    dpo_loss,
    encode_answer,
    first_difference,
    pick_cubes,
    pick_pairs,
    split_pairs,
)
from papercube.sft import IGNORE, decode_moves

# --- plumbing (no torch) -----------------------------------------------------------------


def test_pick_cubes_never_touches_the_probing_cubes():
    distances = np.array([5] * 10 + [6] * 30 + [5] * N_PROBE_CUBES)
    idx = pick_cubes(distances, {5: None, 6: 20}, np.random.default_rng(0))
    assert len(idx) == 30 and len(set(idx.tolist())) == 30
    assert idx.max() < 40
    assert (distances[idx] == 5).sum() == 10
    with pytest.raises(ValueError):
        pick_cubes(distances, {5: 11}, np.random.default_rng(0))


def test_answer_status():
    base = {"valid": True, "length": 5, "solved": False}
    assert answer_status(base) == FAILED
    assert answer_status({**base, "solved": True}) == SOLVED_IT
    assert answer_status({**base, "valid": False}) == UNUSABLE
    assert answer_status({**base, "length": MAX_STORED + 1}) == UNUSABLE


def fake_samples(answers):
    """answers: one list per cube of (moves, status)."""
    return {
        "states": np.arange(len(answers) * 24, dtype=np.int64).reshape(-1, 24),
        "distances": np.arange(len(answers), dtype=np.uint8),
        "moves": np.array([[encode_answer(m) for m, _ in row] for row in answers]),
        "status": np.array([[s for _, s in row] for row in answers], dtype=np.uint8),
    }


def test_pick_pairs():
    samples = fake_samples([
        [(["U"], SOLVED_IT), (["R"], FAILED), (["F"], FAILED), (["R"], FAILED)],  # 2 pairs
        [(["U"], FAILED)] * 4,  # nothing good
        [(["U"], SOLVED_IT)] * 4,  # nothing bad
        [(["U"], SOLVED_IT), (["R"], FAILED), (["U"], SOLVED_IT), ([], UNUSABLE)],  # 1 pair
    ])
    pairs = pick_pairs(samples, max_per_cube=2, rng=np.random.default_rng(0))
    assert pairs["cube"].tolist() == [0, 0, 3]
    assert pairs["distances"].tolist() == [0, 0, 3]
    assert (pairs["states"] == samples["states"][[0, 0, 3]]).all()
    assert [decode_moves(g) for g in pairs["good"]] == [["U"]] * 3
    assert sorted(decode_moves(b)[0] for b in pairs["bad"][:2]) == ["F", "R"]  # no repeats
    assert decode_moves(pairs["bad"][2]) == ["R"]


def test_first_difference():
    good = np.array([encode_answer(m) for m in (["U", "R"], ["U", "R"], ["U", "R"])])
    bad = np.array([encode_answer(m) for m in (["F", "R"], ["U", "F"], ["U", "R", "F"])])
    assert first_difference(good, bad).tolist() == [0, 1, 2]


def test_split_pairs_keeps_cubes_together():
    cube = np.repeat(np.arange(100), 2)
    train, val = split_pairs(cube, 20, np.random.default_rng(0))
    assert len(val) == 20
    assert sorted([*train, *val]) == list(range(200))
    assert not set(cube[train]) & set(cube[val])


# --- dpo_loss (needs torch) ------------------------------------------------------------------


def test_dpo_loss_starts_at_ln_2():
    torch = pytest.importorskip("torch")
    good, bad = torch.tensor([-3.0, -8.0]), torch.tensor([-5.0, -2.0])
    loss = dpo_loss(good, bad, good, bad, beta=0.1)
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)


def test_dpo_loss_by_hand():
    torch = pytest.importorskip("torch")
    # Pair 1: good went up by 1, bad went down by 2, so the margin is 3. Pair 2: margin -2.
    loss = dpo_loss(torch.tensor([-3.0, -6.0]), torch.tensor([-9.0, -4.0]),
                    torch.tensor([-4.0, -5.0]), torch.tensor([-7.0, -5.0]), beta=0.5)
    want = (math.log(1 + math.exp(-0.5 * 3)) + math.log(1 + math.exp(0.5 * 2))) / 2
    assert loss.item() == pytest.approx(want, abs=1e-5)


def test_dpo_loss_pushes_good_up_and_bad_down():
    torch = pytest.importorskip("torch")
    good, bad = (torch.tensor([-5.0, -5.0], requires_grad=True) for _ in range(2))
    base = torch.tensor([-5.0, -5.0])
    dpo_loss(good, bad, base, base).backward()
    assert (good.grad < 0).all() and (bad.grad > 0).all()  # gradient descent goes the other way


def test_dpo_loss_survives_a_huge_margin():
    torch = pytest.importorskip("torch")
    zero = torch.zeros(1)
    loss = dpo_loss(torch.tensor([-5000.0]), zero, zero, zero, beta=0.1)
    assert loss.item() == pytest.approx(500.0, rel=1e-4)


# --- answer_logprobs (needs torch) -------------------------------------------------------------


def tiny_model_and_batch():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from papercube.sft import collate

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    # Different prompt and answer lengths, so there is padding too.
    examples = [
        ([1, 2, 3, 4, 5, 6], [IGNORE] * 4 + [5, 6]),
        ([7, 8, 9, 10, 11], [IGNORE] * 2 + [9, 10, 11]),
        ([12, 13, 14, 15], [IGNORE] * 3 + [15]),
    ]
    return torch, model, examples, collate(examples, pad_id=0)


def test_answer_logprobs_one_token_at_a_time():
    torch, model, examples, batch = tiny_model_and_batch()
    with torch.no_grad():
        got = answer_logprobs(model, batch)
        assert got.dim() == 2 and got.shape[0] == 3
        for row, (ids, labels) in zip(got, examples):
            want = []
            for t, label in enumerate(labels):
                if label != IGNORE:  # show the model everything before token t, then ask for t
                    last = model(input_ids=torch.tensor([ids[:t]])).logits[0, -1]
                    want.append(torch.log_softmax(last, dim=-1)[label].item())
            written = row[row != 0].tolist()  # a real logprob is never exactly 0 here
            assert written == pytest.approx(want, abs=1e-4)


def test_answer_logprobs_agrees_with_completion_loss():
    torch, model, _, batch = tiny_model_and_batch()
    from papercube.sft import completion_loss

    n_tokens = (batch["labels"] != IGNORE).sum()
    with torch.no_grad():
        assert torch.allclose(-answer_logprobs(model, batch).sum() / n_tokens, completion_loss(model, batch), atol=1e-5)


def test_answer_logprobs_lets_gradients_through_and_leaves_the_batch_alone():
    torch, model, _, batch = tiny_model_and_batch()
    before = {k: v.clone() for k, v in batch.items()}
    answer_logprobs(model, batch).sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all((batch[k] == before[k]).all() for k in batch)
