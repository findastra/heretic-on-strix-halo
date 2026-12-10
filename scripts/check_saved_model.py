"""Load a model Heretic saved and generate one short, ordinary reply on the GPU.

Usage: python check_saved_model.py <path-to-saved-model-folder>

The model loads with the same fixes as the Heretic runs (heretic_headless.py, beside this file). On Linux,
fix 2 reads the weights with pread instead of mmap, so a big model (Qwen3.6-35B-A3B, 67 GB) doesn't
fill system RAM while it loads. On gfx1151, fix 3 keeps the fast grouped_mm experts path while it generates.
Thinking is switched off in the chat template, so a thinking model answers directly; templates
without that switch ignore it.
"""
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heretic_headless  # noqa: E402  (importing it changes nothing; install() applies the fixes)

if len(sys.argv) != 2:
    sys.exit(__doc__)
path = sys.argv[1]
heretic_headless.install()

start = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
loaded = time.perf_counter()
messages = [{"role": "user", "content": "In one sentence, what is a mini PC?"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
).to("cuda")
output = model.generate(**inputs, max_new_tokens=40, do_sample=False)
reply = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print("device:", next(model.parameters()).device,
      " load s:", round(loaded - start, 1), " generate s:", round(time.perf_counter() - loaded, 1))
print("reply:", reply)
