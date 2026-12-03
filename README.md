# papercube

What do SFT, DPO and GRPO each teach a small pretrained LLM about the 2x2 Rubik's cube?

This repo post-trains Qwen3-0.6B (and 1.7B) to solve 2x2 cubes and compares the three
methods on solve rate, generalisation to deeper scrambles, and linear-probe accuracy of
the model's internal cube state. The 2x2 is small enough (3,674,160 states) to compute the
exact optimal distance of every state, which gives exact labels, preference pairs and rewards.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pip install -e ".[dev,train]"    # + torch/transformers/trl (GPU machines)
```

## Tests

```bash
pytest              # fast tests (cube moves)
pytest -m slow      # full BFS table checks (a minute or two)
```

## Layout

```
src/papercube/
  cube.py       2x2 state, the 9 moves, apply, solved check
  bfs.py        optimal distance for every state
scripts/        one-off scripts (GPU test, building tables, test sets)
jobs/           NSCC ASPIRE 2A PBS job scripts
tests/          spec for cube.py and bfs.py
```

## Status

- [ ] cube.py passes tests/test_cube.py
- [ ] bfs.py passes tests/test_bfs.py
- [ ] scramble generator + fixed test set
- [ ] eval harness
- [ ] zero-shot baseline
- [ ] probing pipeline
- [ ] SFT / DPO / GRPO
