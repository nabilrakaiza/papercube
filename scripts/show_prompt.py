"""Print the full prompt for a random state and count its tokens with Qwen3's tokenizer.

Usage:  python scripts/show_prompt.py [--model Qwen/Qwen3-0.6B] [--seed 0]
Needs `pip install transformers` (the tokenizer downloads once from Hugging Face).
"""

import argparse
import random

from transformers import AutoTokenizer

from papercube.cube import MOVES, SOLVED, apply_moves
from papercube.prompt import build_prompt, completion_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    state = apply_moves(SOLVED, [rng.choice(MOVES) for _ in range(15)])
    tok = AutoTokenizer.from_pretrained(args.model)

    prompt = build_prompt(tok, state)
    target = completion_text(["R", "U'", "F2", "U", "R2", "F'", "U2", "R", "F"])
    print(prompt + target)
    print("\n" + "-" * 60)
    print(f"prompt tokens: {len(tok(prompt)['input_ids'])}")
    print(f"answer tokens (9 moves): {len(tok(target)['input_ids'])}")

    # Do stickers tokenize one per token? Show the tokens of the first face line.
    first_line = prompt.split("F: ", 1)[1].split("\n", 1)[0]
    pieces = tok.tokenize("F: " + first_line)
    print(f"tokens for 'F: {first_line}': {pieces}")


if __name__ == "__main__":
    main()
