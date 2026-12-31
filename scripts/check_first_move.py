"""Is the model only bad at the *first* move?

scripts/eval_sft.py showed that the model's first move is no better than random, even on
easy cubes, while its later moves are nearly perfect. Here we ask about the same cubes in
different ways, always for the next move from the same cube:

    first move   the normal prompt, nothing given
    U U'         the normal prompt, with "U U'" already written (it cancels out)
    R R', F F'   the same with other pairs
    1 random     the prompt shows the cube one random move away, and that move is given
    2 random     the same with two random moves

If the model does much better in the other rows, it can solve these cubes and the first
position is the problem.

Usage (on a GPU; letters models only):
    python scripts/check_first_move.py --model checkpoints/sft_letters_full/step_028065
Output: results/first_move_<name>.json, plus two tables.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from papercube.bfs import DistanceTable
from papercube.cube import MOVES, apply_moves, inverse
from papercube.data import load_states
from papercube.evaluate import score, score_next_move
from papercube.prompt import LETTER_TO_MOVE, MOVE_TO_LETTER, build_prompt, parse_moves
from zero_shot import sample_per_depth  # same folder


def setups(cubes, rng):
    """{name: [(cube in the prompt, moves already given), ...]}. After the given moves, the
    cube is always the one we want to ask about."""
    out = {"first move": [(c, []) for c in cubes]}
    for face in "URF":
        out[f"{face} {face}'"] = [(c, [face, face + "'"]) for c in cubes]
    for n in (1, 2):
        rows = []
        for c in cubes:
            given = [rng.choice(MOVES)]
            while len(given) < n:  # never turn the same face twice in a row
                given.append(rng.choice([m for m in MOVES if m[0] != given[-1][0]]))
            rows.append((apply_moves(c, [inverse(m) for m in reversed(given)]), given))
        out[f"{n} random"] = rows
    for rows in out.values():
        assert all(apply_moves(start, given) == c for (start, given), c in zip(rows, cubes))
    return out


@torch.no_grad()
def answer(model, tok, rows, batch_size, device):
    """What the model writes after the prompt and the given moves, one text per row."""
    letter_id = {}
    for move, letter in MOVE_TO_LETTER.items():
        for text in (letter, " " + letter):
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) != 1:
                raise ValueError(f"{text!r} is not a single token")
            letter_id[text] = ids[0]
    texts = []
    for i in range(0, len(rows), batch_size):
        ids = []
        for start, given in rows[i : i + batch_size]:
            prompt = tok(build_prompt(tok, start, "letters"), add_special_tokens=False)["input_ids"]
            letters = [MOVE_TO_LETTER[m] for m in given]
            # As in a normal answer: no space before the first letter, a space before the rest.
            ids.append(prompt + [letter_id[x if j == 0 else " " + x] for j, x in enumerate(letters)])
        width = max(map(len, ids))
        input_ids = torch.tensor([[tok.pad_token_id] * (width - len(x)) + x for x in ids], device=device)
        mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids], device=device)
        out = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=20, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        texts.extend(tok.batch_decode(out[:, width:], skip_special_tokens=True))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-per-depth", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    states, dists = load_states(args.data_dir / "splits" / "test.npz")
    cubes = sample_per_depth(states, dists, args.n_per_depth, args.seed)
    depths = [table.distance(c) for c in cubes]
    print(f"{args.model}: {len(cubes)} test cubes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device).eval()

    next_move, solved = {}, {}
    chance = defaultdict(list)
    for name, rows in setups(cubes, random.Random(args.seed)).items():
        good, done = defaultdict(list), defaultdict(list)
        for cube, d, text in zip(cubes, depths, answer(model, tok, rows, args.batch_size, device)):
            first = text.replace("</answer>", " ").split()[:1]
            r = score_next_move(table, cube, LETTER_TO_MOVE.get(first[0]) if first else None)
            good[d].append(r["optimal"])
            if name == "first move":
                chance[d].append(r["chance"])
            done[d].append(score(table, cube, parse_moves(text, "letters"))["solved"])
        next_move[name] = {d: sum(v) / len(v) for d, v in good.items()}
        solved[name] = {d: sum(v) / len(v) for d, v in done.items()}
        print(f"  finished {name}", flush=True)
    next_move["random guess"] = {d: sum(v) / len(v) for d, v in chance.items()}

    def show(title, rows):
        print(f"\n{title}\n{'moves to go':>12} " + " ".join(f"{d:>6}" for d in sorted(chance)))
        for name, row in rows.items():
            print(f"{name:>12} " + " ".join(f"{100 * row[d]:5.1f}%" for d in sorted(chance)))

    show("Is the next move optimal?", next_move)
    show("Does the rest of its answer solve the cube?", solved)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"first_move_{'_'.join(Path(args.model).parts[-2:])}.json"
    path.write_text(json.dumps({"model": args.model, "next_move": next_move, "solved": solved}, indent=2))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
