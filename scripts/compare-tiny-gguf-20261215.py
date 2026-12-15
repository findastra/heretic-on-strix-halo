"""Compare llama.cpp's next-token predictions on a GGUF of a small Qwen4 with transformers' own, on the CPU.

Usage: python compare-tiny-gguf-20261215.py MODEL_FOLDER SERVER_URL

MODEL_FOLDER is the Hugging Face folder the GGUF was converted from, and SERVER_URL a llama-server on 127.0.0.1
serving that GGUF. For each prompt it checks that both sides cut the text into the same tokens, that both pick the
same next token, and how far apart llama.cpp's log-probabilities for its five likeliest tokens are from
transformers' for the same tokens. Exits 1 if any check fails. By Astra.
"""
import json
import math
import sys
import urllib.request

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

FOLDER, URL = sys.argv[1], sys.argv[2].rstrip("/")
PROMPTS = [
    "The capital of France is",
    "def add(a, b):\n    return",
    "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>",
]
LIMIT = 1e-3  # largest log-probability gap allowed, for an f32 GGUF


def post(path, body):
    request = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


tokenizer = AutoTokenizer.from_pretrained(FOLDER)
model = AutoModelForImageTextToText.from_pretrained(FOLDER, dtype=torch.float32, device_map="cpu").eval()
failed = False
for prompt in PROMPTS:
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    theirs = post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
    with torch.no_grad():
        logprobs = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].float(), -1)
    reply = post("/completion", {"prompt": ids, "n_predict": 1, "n_probs": 5, "temperature": 0,
                                 "cache_prompt": False})
    top = reply["completion_probabilities"][0]["top_logprobs"]
    gaps = [abs(t["logprob"] - float(logprobs[t["id"]])) for t in top]
    same_tokens = theirs == ids
    same_pick = top[0]["id"] == int(torch.argmax(logprobs))
    ok = same_tokens and same_pick and max(gaps) < LIMIT
    failed |= not ok
    print(f"{'PASS' if ok else 'FAIL'} {prompt[:40]!r}: {len(ids)} tokens, same tokens {same_tokens}, "
          f"same next token {same_pick} (id {top[0]['id']}), largest log-prob gap {max(gaps):.2e} "
          f"(log-prob {top[0]['logprob']:.4f} vs {math.log(1 / len(logprobs)):.4f} for an even guess)")
sys.exit(1 if failed else 0)
