"""Test a trained model on the test set, in four ways.

Usage (from the repo root, on a GPU):
    python scripts/eval_sft.py --model checkpoints/sft_letters_full/step_028065
    python scripts/eval_sft.py --model ... --n-per-depth 5      # quick check

1. normal     write the whole answer at once (greedy), as in the training evals
2. next move  given the first moves of a correct solution, is the next move optimal?
3. sampling   --n-samples random tries per cube (temperature 1, as in GRPO)
4. one by one ask for one move, apply it, show the new cube, repeat

Test 4 shows the model cubes of depth 1-3, which it never saw as a prompt in training. So
it can fail right at the end for that reason. "closest" shows how near to solved it got.

Only for models trained with --notation letters: test 2 relies on one token per move.

Output: results/eval_<name>.json, plus tables.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from papercube.bfs import DistanceTable
from papercube.cube import apply_move
from papercube.data import load_states
from papercube.evaluate import closed_loop, format_table, score, score_next_move, summarize
from papercube.prompt import LETTER_TO_MOVE, MOVE_TO_LETTER, build_prompt, completion_text, parse_moves
from papercube.sft import collate
from papercube.solve import optimal_solution
from zero_shot import generate, sample_per_depth  # same folder

NOTATION = "letters"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def pct(x) -> str:
    return "    - " if x is None else f"{100 * x:5.1f}%"


def by_depth(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[r["depth"]].append(r)
    out = {str(d): mean(r[key] for r in groups[d]) for d in sorted(groups)}
    out["all"] = mean(r[key] for r in records)
    return out


@torch.no_grad()
def test_next_move(model, tok, table, states, batch_size, device):
    """One record per (cube, number of correct moves already given)."""
    def ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    records = []
    for i in range(0, len(states), batch_size):
        rows, solutions, starts = [], [], []
        for s in states[i : i + batch_size]:
            moves = optimal_solution(table, s)
            prompt_ids, answer_ids = ids(build_prompt(tok, s, NOTATION)), ids(completion_text(moves, NOTATION))
            letters = [tok.decode([i]).strip() for i in answer_ids[: len(moves)]]
            if letters != [MOVE_TO_LETTER[m] for m in moves]:
                raise ValueError(f"this tokenizer doesn't keep each move as one token: {letters}")
            rows.append((prompt_ids + answer_ids, prompt_ids + answer_ids))
            solutions.append(moves)
            starts.append(len(prompt_ids) - 1)  # the token that predicts the first move
        batch = collate(rows, tok.pad_token_id)
        keep = batch["input_ids"].shape[1] - min(starts)
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            logits_to_keep=keep,
        ).logits
        guesses = logits.argmax(dim=-1).cpu()
        offset = batch["input_ids"].shape[1] - keep
        for row, (s, moves, start) in enumerate(zip(states[i : i + batch_size], solutions, starts)):
            for t, move in enumerate(moves):
                text = tok.decode([int(guesses[row, start - offset + t])]).strip()
                r = score_next_move(table, s, LETTER_TO_MOVE.get(text))
                records.append({"depth": len(moves), "given": t, "same_as_label": LETTER_TO_MOVE.get(text) == move, **r})
                s = apply_move(s, move)
    return records


@torch.no_grad()
def test_sampling(model, tok, table, states, n_samples, batch_size, max_new_tokens, device):
    """One record per cube: how many of n_samples random answers solve it."""
    records = []
    for i in range(0, len(states), batch_size):
        chunk = states[i : i + batch_size]
        enc = tok([build_prompt(tok, s, NOTATION) for s in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        # Set every sampling option: the model's own defaults are sharper than plain sampling.
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0,
                             top_k=0, num_return_sequences=n_samples, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for j, s in enumerate(chunk):
            tries = [score(table, s, parse_moves(t, NOTATION)) for t in texts[j * n_samples : (j + 1) * n_samples]]
            n_solved = sum(r["solved"] for r in tries)
            records.append({
                "depth": tries[0]["depth"],
                "per_try": n_solved / n_samples,
                "any": n_solved > 0,
                "distinct": len(set(texts[j * n_samples : (j + 1) * n_samples])) / n_samples,
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-per-depth", type=int, default=200)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=14, help="move limit in the one-by-one test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    table = DistanceTable.load(args.data_dir / "dist_table.pkl")
    states, dists = load_states(args.data_dir / "splits" / "test.npz")
    states = sample_per_depth(states, dists, args.n_per_depth, args.seed)
    print(f"{args.model}: {len(states)} test cubes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device).eval()
    results = {"config": {k: str(v) for k, v in vars(args).items()}}

    start = time.time()

    def done(name):
        print(f"({name}: {time.time() - start:.0f}s since start)", flush=True)

    # 1. normal
    prompts = [build_prompt(tok, s, NOTATION) for s in states]
    raw = generate(model, tok, prompts, args.max_new_tokens, args.batch_size, device)
    records = [score(table, s, parse_moves(t, NOTATION)) for s, t in zip(states, raw)]
    results["normal"] = summarize(records)
    print("\n=== 1. Whole answer at once\n" + format_table(results["normal"]))
    done("normal")

    # 2. next move
    records = test_next_move(model, tok, table, states, args.batch_size, device)
    cells = defaultdict(list)
    for r in records:
        cells[r["given"], r["to_go"]].append(r["optimal"])
    given, to_go = sorted({g for g, _ in cells}), sorted({d for _, d in cells})
    results["next_move"] = {
        "by_given_and_to_go": {f"{g},{d}": {"n": len(v), "optimal": mean(v)} for (g, d), v in sorted(cells.items())},
        "chance_by_to_go": {str(d): mean(r["chance"] for r in records if r["to_go"] == d) for d in to_go},
        "all": mean(r["optimal"] for r in records),
        "same_as_label": mean(r["same_as_label"] for r in records),
        "valid": mean(r["valid"] for r in records),
    }
    print("\n=== 2. Is the next move optimal?")
    print("Rows: correct moves already given. Columns: moves still to go.")
    print("given " + " ".join(f"{d:>6}" for d in to_go))
    for g in given:
        print(f"{g:>5} " + " ".join(pct(mean(cells.get((g, d), []))) for d in to_go))
    print("chance" + " ".join(pct(results["next_move"]["chance_by_to_go"][str(d)]) for d in to_go))
    done("next move")

    # 3. sampling
    records = test_sampling(model, tok, table, states, args.n_samples, max(1, args.batch_size // 4),
                            args.max_new_tokens, device)
    results["sampling"] = {k: by_depth(records, k) for k in ("per_try", "any", "distinct")}
    print(f"\n=== 3. {args.n_samples} random tries per cube")
    print("depth  one try  any try  distinct answers")
    for d in results["sampling"]["any"]:
        row = [pct(results["sampling"][k][d]) for k in ("per_try", "any", "distinct")]
        print(f"{d:>5}  {row[0]:>7}  {row[1]:>7}  {row[2]:>7}")
    done("sampling")

    # 4. one move at a time
    def next_moves(cubes):
        prompts = [build_prompt(tok, s, NOTATION) for s in cubes]
        moves = []
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            with torch.no_grad():
                last = model(**enc, logits_to_keep=1).logits[:, -1].argmax(dim=-1)
            moves.extend(LETTER_TO_MOVE.get(tok.decode([int(t)]).strip()) for t in last)
        return moves

    records = closed_loop(table, states, next_moves, args.max_steps)
    results["one_by_one"] = {k: by_depth(records, k) for k in ("solved", "optimal", "closest")}
    print(f"\n=== 4. One move at a time, at most {args.max_steps} moves")
    print("depth   solved  optimal  closest it got (moves from solved, average)")
    for d in results["one_by_one"]["solved"]:
        r = {k: results["one_by_one"][k][d] for k in ("solved", "optimal", "closest")}
        print(f"{d:>5}  {pct(r['solved']):>7}  {pct(r['optimal']):>7}  {r['closest']:.2f}")
    done("one by one")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"eval_{'_'.join(Path(args.model).parts[-2:])}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
