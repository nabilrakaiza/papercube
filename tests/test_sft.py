import numpy as np
import pytest

from papercube.cube import MOVES
from papercube.prompt import ANSWER_PREFIX
from papercube.sft import (
    IGNORE,
    MAX_MOVES,
    decode_moves,
    encode_moves,
    load_sft,
    mix_indices,
    save_sft,
    select_indices,
    tokenize_example,
)


def test_encode_decode_round_trip():
    for moves in [[], ["U"], ["R", "U'", "F2"], MOVES + ["U", "R"]]:
        row = encode_moves(moves)
        assert row.shape == (MAX_MOVES,) and row.dtype == np.int8
        assert decode_moves(row) == moves


def test_encode_rejects_too_many_moves():
    with pytest.raises(ValueError):
        encode_moves(["U"] * (MAX_MOVES + 1))


def test_select_keeps_every_shallow_state():
    distances = np.array([4, 9, 9, 5, 10, 8, 6, 9, 7, 10] * 10)
    idx = select_indices(distances, 50, keep_all_below=7, rng=np.random.default_rng(0))
    assert len(idx) == 50 and len(set(idx.tolist())) == 50
    shallow = set(np.flatnonzero(distances < 7).tolist())
    assert shallow <= set(idx.tolist())


def test_select_errors_when_asking_for_too_much():
    distances = np.array([4, 5, 9, 9])
    with pytest.raises(ValueError):
        select_indices(distances, 1, keep_all_below=7, rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        select_indices(distances, 5, keep_all_below=7, rng=np.random.default_rng(0))


def test_mix_gives_the_right_number_of_each_depth():
    distances = np.array([4] * 3 + [5] * 10 + [9] * 100)
    idx = mix_indices(distances, {4: 7, 5: 10, 9: 40}, np.random.default_rng(0))
    assert np.bincount(distances[idx], minlength=10)[[4, 5, 9]].tolist() == [7, 10, 40]
    times = np.bincount(idx, minlength=len(distances))
    assert sorted(times[:3].tolist()) == [2, 2, 3]  # 7 from 3 states, spread evenly
    assert (times[3:13] == 1).all() and times[13:].max() == 1
    assert (idx == mix_indices(distances, {4: 7, 5: 10, 9: 40}, np.random.default_rng(0))).all()


def test_mix_errors_on_a_missing_depth():
    with pytest.raises(ValueError):
        mix_indices(np.array([9, 9]), {4: 5}, np.random.default_rng(0))


def test_save_load_round_trip(tmp_path):
    states = np.arange(48, dtype=np.uint8).reshape(2, 24) % 6
    dists = np.array([3, 1], dtype=np.uint8)
    moves = np.stack([encode_moves(["U", "R", "F"]), encode_moves(["F2"])])
    save_sft(tmp_path / "x.npz", states, dists, moves)
    got = load_sft(tmp_path / "x.npz")
    assert (got["states"] == states).all() and (got["distances"] == dists).all()
    assert decode_moves(got["moves"][1]) == ["F2"]


class CharTokenizer:
    """Stand-in for a HF tokenizer: one token per character."""

    eos_token = "\x00"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "".join(m["content"] for m in messages) + "|assistant|"


def test_tokenize_masks_the_prompt():
    tok = CharTokenizer()
    state = tuple(i // 4 for i in range(24))
    ids, labels = tokenize_example(tok, state, ["R", "U'"])
    text = "".join(chr(i) for i in ids)
    assert text.endswith(ANSWER_PREFIX + "R U'</answer>" + tok.eos_token)
    n_completion = len("R U'</answer>") + 1
    assert labels[-n_completion:] == ids[-n_completion:]
    assert all(x == IGNORE for x in labels[:-n_completion])


def test_completion_loss_matches_hf_loss():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from papercube.sft import collate, completion_loss

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    # Different prompt and completion lengths, right-padded.
    examples = [([1, 2, 3, 4, 5, 6], [IGNORE] * 4 + [5, 6]), ([7, 8, 9, 10, 11], [IGNORE] * 2 + [9, 10, 11])]
    batch = collate(examples, pad_id=0)
    with torch.no_grad():
        ours = completion_loss(model, batch)
        ref = model(**batch).loss
    assert torch.allclose(ours, ref, atol=1e-5)


def test_collate_pads_on_the_right():
    pytest.importorskip("torch")
    from papercube.sft import collate

    batch = collate([([1, 2, 3], [IGNORE, 2, 3]), ([4, 5], [IGNORE, 5])], pad_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert batch["labels"].tolist() == [[IGNORE, 2, 3], [IGNORE, 5, IGNORE]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
