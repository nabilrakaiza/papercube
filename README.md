# papercube

What do SFT, DPO and GRPO each teach a small pretrained LLM about the 2x2 Rubik's cube?

This repo post-trains Qwen3-0.6B (and 1.7B) to solve 2x2 cubes and compares the three
methods on solve rate, generalisation to deeper scrambles, and linear-probe accuracy of
the model's internal cube state. The 2x2 is small enough (3,674,160 states) to compute the
exact optimal distance of every state, which gives exact labels, preference pairs and rewards.

## Cube representation

A state is a tuple of 24 colour ints. Faces are stored in the order F, U, R, D, L, B
(colour = face index), and each face is numbered clockwise from its top-left sticker,
looking straight at that face. Laid out as the standard cube net:

![Sticker layout](docs/sticker_layout.svg)

```
            +----+----+
            |  4 |  5 |
            +- U -----+
            |  7 |  6 |
  +----+----+----+----+----+----+----+----+
  | 16 | 17 |  0 |  1 |  8 |  9 | 20 | 21 |
  +- L -----+- F -----+- R -----+- B -----+
  | 19 | 18 |  3 |  2 | 11 | 10 | 23 | 22 |
  +----+----+----+----+----+----+----+----+
            | 12 | 13 |
            +- D -----+
            | 15 | 14 |
            +----+----+
```

Only U, R and F turn, so the down-back-left corner (stickers 15, 19, 23) never moves and
every cube position has exactly one representation.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pip install -e ".[dev,train]"    # + torch/transformers/trl (GPU machines)
```

## Tests

```bash
pytest              # fast tests (cube moves)
pytest -m slow      # BFS, solver and split checks (several minutes)
```

## Layout

```
src/papercube/
  cube.py       2x2 state, the 9 moves, apply, solved check
  bfs.py        optimal distance for every state (+ states_at, save/load)
  solve.py      optimal moves / solutions, optionally avoiding given states
  split.py      path-disjoint test set, val, D1 (SFT) and D2 (DPO/GRPO) splits
  data.py       save / load state lists as .npz
  prompt.py     state -> LLM prompt (Qwen3 chat, thinking off), output -> moves
  evaluate.py   score answers (solved, gap, validity, progress) and summarise per depth
scripts/        one-off scripts (GPU test, building tables, test sets)
jobs/           NSCC ASPIRE 2A PBS job scripts
tests/          spec for cube.py and bfs.py
```

## Status

- [x] cube.py passes tests/test_cube.py
- [x] bfs.py passes tests/test_bfs.py
- [x] bfs.py: states_at, save/load (tests/test_bfs.py)
- [x] solve.py passes tests/test_solve.py
- [x] split.py passes tests/test_split.py
- [x] scripts/make_splits.py writes data/ splits
- [x] prompt format (src/papercube/prompt.py)
- [x] eval harness (src/papercube/evaluate.py)
- [x] zero-shot + few-shot baselines (Qwen3-0.6B: 0% solved, copies from the prompt; summaries in docs/results/)
- [ ] probing code: states_along, collect_activations, fit_probe, probe_accuracy (src/papercube/probe.py); run with jobs/probe_sft.pbs
- [x] SFT code: select_indices, tokenize_example, collate, completion_loss (src/papercube/sft.py), train() loop (scripts/train_sft.py)
- [x] SFT run (Qwen3-0.6B, 500k examples, deterministic targets): 0% solved, val loss 15.9 per answer (guessing without the cube: 16.6)
- [x] SFT run with one letter per move (jobs/train_sft_letters.pbs): 0.2% solved, val loss 13.5 per answer
- [x] SFT run with learning rate 1e-4 (jobs/train_sft_lr1e-4.pbs): 0% solved, val loss 16.1 per answer
- [x] SFT run with letters on all 1.8M states (jobs/train_sft_letters_full.pbs): 1.3% solved, val loss 8.0 per answer
- [x] test-set eval (jobs/eval_sft.pbs): 2.5% solved. Later moves are near perfect with <= 4 to go, but the first move is no better than random (jobs/check_first_move.pbs)
- [ ] second SFT stage with more easy cubes (jobs/train_sft_letters_mix.pbs)
- [ ] DPO / GRPO
