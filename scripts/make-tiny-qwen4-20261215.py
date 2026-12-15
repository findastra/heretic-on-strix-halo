#!/usr/bin/env python3
"""Make a tiny Qwen4 with random weights, laid out like the real Qwen/Qwen4-35B-A3B, so the Qwen4 port of Heretic and
the house add-ons can be tested on any computer without the 114 GB download.

It reads Qwen4-35B-A3B's own config.json and shrinks only the sizes:
  - 8 layers in the real order (three linear-attention layers, then one sparse-attention layer, twice);
  - 64 features per residual stream, 2 attention heads of 32, linear-attention heads of 16;
  - 8 routed experts with 2 active, plus the shared expert;
  - the word table (the hashed n-gram embedding, "PLE", at layer 2) with about 16,000 rows instead of 160 million;
  - a vision tower of 2 blocks.
Everything Qwen4 adds over Qwen3.6 stays in: 4 residual streams (hc_count, the "gated residual"), the sparse-attention
indexer (its budget is small enough here that it really picks tokens in short prompts), the word table, and the full
vocabulary of 248,320 tokens, so the real tokenizer works unchanged.

The folder gets the same tokenizer files as the real repo: the top-level tokenizer_config.json and processor configs,
which point at Qwen's own Python code (tokenization_qwen4.py, processing_qwen4.py; never downloaded or run here), and
tokenizer-compat/, the plain Hugging Face tokenizer and Jinja chat template that llama.cpp uses as well.

Downloads, once, into the Hugging Face cache: config.json, the tokenizer and processor configs and tokenizer-compat/
(about 12 MB), all at a pinned commit of Qwen/Qwen4-35B-A3B. No weights.

Usage: python make-tiny-qwen4-20261215.py OUTPUT_FOLDER [--dtype float32|bfloat16] [--seed N]

By Astra.
"""
import argparse
import json
import pathlib
import shutil
import sys

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"  # the repo's commit of 2026-12-08

# Copied from the real repo as they are. The top-level tokenizer and processor configs name Qwen's own Python code in
# their auto_map; they are here so the folder has the real layout, which the port has to cope with.
COPIED = [
    "generation_config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/chat_template.jinja",
]

# The sizes that change. Every other text_config value is the real model's.
TEXT = {
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "hc_lowrank": 16,
    "indexer_n_heads": 2,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    # As wide as the hidden state, as in the real model (2048 = 2048): llama.cpp builds the word table's key and
    # value weights at the hidden size, so a narrower table converts to GGUF but won't load (seen 2026-12-15).
    "ple_embed_dim": 64,
    "ngram_vocab_size_base": 1000,
    "make_ngram_vocab_size_divisible_by": 64,
    "split_ngram_parts": 4,
}
# RoPE covers head_dim * partial_rotary_factor = 32 * 0.25 = 8 dimensions, so its three multimodal sections must add
# up to 8 / 2 = 4 (the real model: 256 * 0.25 / 2 = 32 = 11 + 11 + 10).
MROPE_SECTION = [2, 1, 1]
VISION = {"depth": 2, "hidden_size": 32, "num_heads": 2, "intermediate_size": 64}


def download(name):
    from huggingface_hub import hf_hub_download

    return pathlib.Path(hf_hub_download(REPO, name, revision=REVISION))


def tiny_config(real):
    config = json.loads(json.dumps(real))
    text = config["text_config"]
    layer_types = text["layer_types"][: TEXT["num_hidden_layers"]]
    text.update(TEXT)
    text["layer_types"] = layer_types
    text["rope_parameters"]["mrope_section"] = MROPE_SECTION
    text["dtype"] = None
    vision = config["vision_config"]
    vision.update(VISION)
    vision["out_hidden_size"] = TEXT["hidden_size"]
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--seed", type=int, default=1215)
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

    out = args.output
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    real = json.loads(download("config.json").read_text(encoding="utf-8"))
    config_dict = tiny_config(real)
    (out / "config.json").write_text(json.dumps(config_dict, indent=2) + "\n", encoding="utf-8")
    config = AutoConfig.from_pretrained(out)  # checks the shrunk sizes against Qwen4's own rules

    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForImageTextToText.from_config(config, dtype=dtype)
    model.eval()
    model.save_pretrained(out)

    for name in COPIED:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(download(name), target)

    # A first forward pass through the real chat template, so a broken folder fails here and not in a test.
    tokenizer = AutoTokenizer.from_pretrained(out, subfolder="tokenizer-compat")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hello in five words."}], add_generation_prompt=True, tokenize=False
    )
    ids = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model(**ids, output_hidden_states=True)

    text = model.config.text_config
    counts = {
        "all": sum(p.numel() for p in model.parameters()),
        "word table": sum(p.numel() for n, p in model.named_parameters() if "ngram_embedding" in n),
        "vision": sum(p.numel() for n, p in model.named_parameters() if ".visual." in f".{n}"),
    }
    summary = {
        "folder": str(out),
        "source": f"{REPO}@{REVISION[:12]}",
        "dtype": args.dtype,
        "layers": list(text.layer_types),
        "hidden_size": text.hidden_size,
        "hc_count": text.hc_count,
        "experts": f"{text.num_experts} routed, {text.num_experts_per_tok} active, 1 shared",
        "parameters": counts,
        "prompt_tokens": int(ids["input_ids"].shape[1]),
        "prompt_ends_with": repr(prompt[-30:]),
        "hidden_state_widths": sorted({int(h.shape[-1]) for h in output.hidden_states}),
        "logits_shape": list(output.logits.shape),
    }
    (out / "tiny-qwen4-made.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
