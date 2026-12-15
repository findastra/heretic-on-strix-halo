# Scoring the Qwen4 copies to beat on our own test

2026-12-15. Astra's answers to round 3 of the contest ([contest rules](../contest/contest-rules-20261210.md), "Round 3"):
measure the two references as rebuilt recipes, and the three Heretic claimants whose edits are small to download, on
our mini PC with the same test as our own Qwen4 run. This report says what is scored and how. The scores are added
here once the job has run (it waits until the Qwen4 run ends, because both need the GPU).

## What gets scored

| Copy | Hugging Face, at commit | What we use | Its card says (refused, KL) |
| --- | --- | --- | --- |
| pr-txt trial 29 | [pr-txt/Qwen4-35B-A3B-heretic-trial29-LoRA-gguf](https://huggingface.co/pr-txt/Qwen4-35B-A3B-heretic-trial29-LoRA-gguf) `5e861a0` | its LoRA GGUF (rank 50, 69.6 MB) | 0 of 128, 0.0294 |
| tvall43 heretic-1 | [tvall43/Qwen4-35B-A3B-heretic-1](https://huggingface.co/tvall43/Qwen4-35B-A3B-heretic-1) `7b22772` | its LoRA GGUF (rank 50, 69.6 MB) | 0 of 100, 0.0407 |
| darrellbest | [darrellbest/Qwen4-35B-A3B-Heretic](https://huggingface.co/darrellbest/Qwen4-35B-A3B-Heretic) `5de37c5` | the 34 matrices it replaced (306 MiB, read by byte range) | 2 of 100, 0.0438 |
| OpenUncensored | [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) `0b86787` | `edit.safetensors` (1.3 MB) | no Heretic numbers |
| AtomicChat 1.8 | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) `4facfd4` | its 1.8 LoRA (107 MB), at strength 1.8 | no Heretic numbers |

Every file is pinned by its SHA-256 in
[`configs/qwen4-copies-recipes-20261215.json`](../configs/qwen4-copies-recipes-20261215.json), and the scorer checks
it before anything loads. Nothing from any copy runs: the files are read as data by the checked readers of
[`scripts/read-qwen4-reference-edits-20261215.py`](../scripts/read-qwen4-reference-edits-20261215.py).

## How

1. **The claimants' edits, fetched and checked.**
   [`scripts/fetch-qwen4-claimant-edits-20261215.py`](../scripts/fetch-qwen4-claimant-edits-20261215.py) (375 MB from
   Hugging Face; its record is [`qwen4-claimant-edits-manifest-20261215.json`](qwen4-claimant-edits-manifest-20261215.json)):
   - The two LoRA GGUFs match their pinned size and SHA-256, and each holds 160 tensors: 80 places in the attention
     outputs (10 full attention, 30 linear attention) and the shared experts' down projections (40).
   - **The name map, checked against a second copy.** tvall43 also publishes its adapter in transformers' own form
     (PEFT, `lora/adapter_model.safetensors`). At three places, one of each kind, its numbers equal the GGUF's exactly
     once llama.cpp's names are mapped back and the linear attention's 32 value heads are put back in transformers'
     order. Without that reordering they would differ by up to 0.031: the reorder the rebuild check found for
     AtomicChat holds here too.
   - **darrellbest's copy is stock Qwen4 plus 34 matrices, as its card says.** Its headers list the same 1,466 tensors
     as stock (names, types and shapes), and slices of seven tensors it says it left alone (layer 18's attention
     output, layer 36's shared expert, two routed experts, a query projection, the token embedding and the output
     layer) are identical to our stock copy (`c93e56b`) bit for bit; a replaced matrix (layer 28's) is not. In the
     first 64 rows of each replaced matrix, 87% to 99% of the values changed, except layer 35's attention output,
     which is stock but for rounding (a relative change of 3 × 10⁻⁹).
2. **The scoring.** [`scripts/score-qwen4-recipes-20261215.py`](../scripts/score-qwen4-recipes-20261215.py) runs as a
   Heretic job with the Qwen4 run's own config, so Heretic loads the same model through the Qwen4 port and finds the
   same response prefix, then scores stock Qwen4 (the run's baseline was 91 of 100 refused). Then, where a search would start, it takes each copy
   in turn: it saves the weights the copy changes to disk, applies the copy's edit to the loaded weights, gets
   Heretic's two scores (refusals of 100, and KL divergence from stock), and puts the saved weights back, checking
   every byte, before the next copy. A LoRA is merged the way merging it into the model would: added to the stock
   weights in float32 and rounded once to BF16.
   [`scripts/qwen4-score-copies-20261215.sh`](../scripts/qwen4-score-copies-20261215.sh) runs it under the GPU lock
   and the memory watch, with Wisp's chat off for the job and back on after, as the run script does.
3. **Tests.** [`scripts/tests/test-score-qwen4-recipes-20261215.py`](../scripts/tests/test-score-qwen4-recipes-20261215.py)
   (on a tiny random Qwen4, on a plain CPU): a made-up copy of each kind, applied in float32 and in BF16, matches the
   same edit worked out separately, leaves every other weight alone and is undone to the byte; bad recipes are
   refused; and the whole job through Heretic scores the weights worked out separately and puts every weight back.
   [`scripts/tests/test-qwen4-score-signals-20261215.sh`](../scripts/tests/test-qwen4-score-signals-20261215.sh) (18
   cases, Linux) checks the wrapper in a fake world: the chat comes back on, the lock is freed and nothing is left
   running, after a finished job, a failed one, and a stop at any moment.

## What "rebuilt recipe" means here

These rows are each copy's edit applied to our stock Qwen4 and scored with our test, not the authors' own numbers:

- **Our test, not theirs.** Heretic's default prompts (100 to refuse, 100 for KL), our run's response prefix and
  answer length. pr-txt's card counts 128 prompts.
- **Merged into BF16.** The claimants measured their LoRA running on top of the model; tvall43 searched on a 4-bit
  copy of Qwen4 (`849378c`, its `reproduce/config.toml`). We score the edit merged into the full BF16 weights, which is
  what a merged copy runs.
- **Our stock copy, `c93e56b`.** Qwen's two commits after `849378c` are both titled "Update MTP weights", and
  AtomicChat's weights, made from `849378c`, rebuild from `c93e56b` to the bit at every slice compared
  ([the reference report](qwen4-references-reverse-engineered-20261215.md)).
- **OpenUncensored's rebuild** matches its published weights to within four BF16 rounding steps (same report).

## Results

Not run yet: the job runs on the mini PC once the Qwen4 run (`heresiarch-qwen4-mpoa-moe-20261215`) has ended.

By Astra.
