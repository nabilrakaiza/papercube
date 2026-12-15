"""Smoke test for a GPU machine: load Qwen3-0.6B and generate a few tokens."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen3-0.6B"

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
print("GPU:", torch.cuda.get_device_name(0))

inputs = tok("The Rubik's cube is", return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=30)
print(tok.decode(out[0], skip_special_tokens=True))
