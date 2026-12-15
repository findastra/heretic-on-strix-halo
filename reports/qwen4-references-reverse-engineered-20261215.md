# Two uncensored copies of Qwen4-35B-A3B, reverse engineered

2026-12-15. Astra asked to take apart the two uncensored Qwen4 copies on Hugging Face and add both to the reference, as
[llmfan46's copy](llmfan46-reverse-engineered-20261210.md) is for Qwen3.6:

| Copy | Hugging Face, at commit | Published | What it ships |
| --- | --- | --- | --- |
| OpenUncensored | [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) `0b86787` | 2026-12-04 | BF16 safetensors, and `edit.safetensors` (1.3 MB), the whole edit |
| AtomicChat 1.8 | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) `4facfd4` | 2026-12-04, last changed 2026-12-14 | GGUFs (v6 and the original 1.8), merged 1.8 BF16, FP8 and NVFP4 safetensors, the 1.8 LoRA (107 MB) and a Repair LoRA (4.0 MB) |

Both are Apache-2.0 and name `Qwen/Qwen4-35B-A3B` as their base. Our stock copy is Qwen's commit `c93e56b`
(2026-12-08). AtomicChat names Qwen's commit `849378c` (2026-12-04) as its source, and OpenUncensored names none.
Qwen's two commits since `849378c` are both titled "Update MTP weights" (the multi-token-prediction layer, which neither
copy edits), and every slice compared below rebuilds from `c93e56b`: AtomicChat's to the bit, OpenUncensored's to
within four BF16 rounding steps.

## How

1. **The small files, checked.** `edit.safetensors`, the 1.8 LoRA and the Repair LoRA match the SHA-256 that Hugging
   Face lists for them. They sit in folders of their own and are only read as data: nothing from either release runs.
2. **[REA](https://github.com/morluto/rea)**, a reverse-engineering toolkit, read the declarations in those files
   without loading any weights: `edit.safetensors` holds 156 float32 tensors (a basis and a strength for each of 78
   matrices), and the 1.8 LoRA holds 244 tensors and 17 metadata keys, the recipe below among them.
3. **File by file against stock.** Hugging Face lists each weight file's size and SHA-256. OpenUncensored changes 17 of
   the 33 shards. AtomicChat's merged BF16 folder changes 22 (shards 12 to 33); its FP8 and NVFP4 folders change all
   33, as a different number format must.
4. **What the edits do.** [`scripts/read-qwen4-reference-edits-20261215.py`](../scripts/read-qwen4-reference-edits-20261215.py)
   reads the edit files with numpy and prints what each one changes, and how the two directions compare.
5. **The rebuild test.** [`scripts/check-qwen4-reference-rebuild-20261215.py`](../scripts/check-qwen4-reference-rebuild-20261215.py)
   reads slices of stock Qwen4 and of each copy's published weights from Hugging Face by byte range (215 MB in all),
   applies the copy's edit file to the stock slice, and compares the result with the published slice, value by value.
   It reads slices, not every weight: parts of 4 of OpenUncensored's 78 edited matrices and 6 of AtomicChat's 122
   edited places.
6. **The files are untrusted.** Both scripts check every length, offset, type and byte range in these files and in
   Hugging Face's answers before using it, require each file's tensors to cover its data exactly, cap how much they
   read, and stop instead of guessing.
   [`scripts/tests/test-qwen4-reference-readers-20261215.py`](../scripts/tests/test-qwen4-reference-readers-20261215.py)
   feeds them broken files and wrong answers to show it.

## OpenUncensored: two directions per layer

`edit.safetensors` holds, for each edited matrix, a basis `B` and a strength `s`, and its own metadata gives the
formula. 78 matrices change, all of them matrices that write into the residual stream (the 2,048 numbers each layer
passes on), in layers 8 to 33 of 40:

| Matrix | Layers | Count |
| --- | --- | --- |
| Linear attention, `linear_attn.out_proj` | 8 to 33, except the full-attention layers | 20 |
| Full attention, `self_attn.o_proj` | 11, 15, 19, 23, 27, 31 | 6 |
| Shared expert, `mlp.shared_expert.down_proj` | 8 to 33 | 26 |
| Routed experts, `mlp.experts.down_proj` (one tensor holds all 256) | 8 to 33 | 26 |

- **One plane per layer.** Every matrix in a layer gets the same `B`: two directions, each of length 1, at right angles
  (largest error 4.3e-07). Their card says why there are two: refusals with thinking off and with thinking on point
  along different directions (cosine about 0.3), found from 128 harmful and 128 harmless prompts, each read with
  thinking off and with thinking on.
- **Neighbouring layers agree.** The planes of two neighbouring layers overlap strongly: principal cosines 0.89 to 0.99
  for the first direction and 0.67 to 0.98 for the second, highest from layer 26 to 32.
- **One strength.** `s` is 1.5 for all 78 matrices.

### What the edit does

**Variables**
- `W` = one stock matrix, for example layer 20's `linear_attn.out_proj` (2,048 rows, one per residual-stream number,
  × 4,096 columns)
- `B` = the layer's two refusal directions side by side: 2,048 rows × 2 columns, from `edit.safetensors`
- `Bᵀ` = `B` turned on its side (2 rows × 2,048 columns)
- `s` = the strength, 1.5, from `edit.safetensors`
- `W'` = the same matrix in OpenUncensored's copy

**Equation**

`W' = W − s × B × Bᵀ × W`

**Scenario, with round numbers:** a column of layer 20's matrix writes 10 units along the first refusal direction and 3
along the second.
- `Bᵀ × W` picks out those two amounts: 10 and 3.
- After the edit: `10 − 1.5 × 10 = −5` along the first, and `3 − 1.5 × 3 = −1.5` along the second.
- So the edit takes away what each matrix writes along the two refusal directions and turns half of it around. Their
  card says the same: the refusal part becomes −0.5 times what it was. Everything at right angles to the plane is
  untouched.

## AtomicChat: one direction for the whole model

The 1.8 LoRA is a GGUF adapter of rank 1. Its own metadata records the recipe: one direction taken at layer 28
(`row = 28`), found with the prompt set `enru_t` (by its name, English and Russian), applied to all writers in all
layers with the same weight, at 122 places:

| Matrix (llama.cpp name) | Hugging Face name | Count |
| --- | --- | --- |
| `ffn_down_exps` | routed experts, `mlp.experts.down_proj` | 40 |
| `ffn_down_shexp` | shared expert, `mlp.shared_expert.down_proj` | 40 |
| `ssm_out` | linear attention, `linear_attn.out_proj` | 30 |
| `attn_output` | full attention, `self_attn.o_proj` | 10 |
| `ple_value` (layer 1) | the word table's output, `layers.1.ple.value_proj` | 1 |
| `token_embd` | the token embedding, `embed_tokens` | 1 |

- **Truly one direction.** All 10,322 output vectors in the adapter, the token embedding's included, point the same way
  (|cosine| 1.000000 with the first).
- **Parts Heretic doesn't touch.** The word table's output and the token embedding are edited too; Heretic 2.1 edits
  neither.
- **Strength 1.8.** The card applies the adapter as `--lora-scaled ./Qwen4-35B-A3B-Uncensored-LoRA.gguf:1.8` to the
  unedited model, and the rebuild test below agrees: at every place it reads, stock plus 1.8 times the adapter is the
  published copy, value for value.
- **v6.** The newer GGUFs add a "shared-expert update" the card doesn't describe, and an optional Repair LoRA: a trained
  correction of rank 8 on the output head (`output.weight`, 248,320 × 2,048), scale 1. The card reports 19.1% fewer
  output tokens and 17.1% less time over 2,400 paired runs with it. v6 exists only as GGUF files.

### The edit, and one detail for Hugging Face weights

**Variables**
- `W` = one stock matrix
- `b` = the direction: 2,048 numbers, the same at every place, from the adapter's `lora_b`
- `a` = how far to move each column of `W` along `b`: one number per column, from the adapter's `lora_a`
- `c` = the strength, 1.8
- `W'` = the same matrix in AtomicChat's 1.8 copy

**Equation**

`W' = W + c × b × a`

**Real scenario:** layer 20's shared expert, `mlp.shared_expert.down_proj`.
- `b` has 2,048 numbers and `a` one per column, so `b × a` is a full table of changes, one for every value of `W`.
- The 1.8 edit moves 86.7% of this matrix's values by at least one BF16 rounding step.
- Stock plus `1.8 × b × a` matches AtomicChat's published matrix in 100.0000% of its values, none even one rounding
  step apart: this matrix of the release is exactly stock plus 1.8 times the adapter.

llama.cpp stores the linear attention's 32 value heads in a different order, so its `ssm_out` columns (32 blocks of
128) must be put back in Hugging Face's order first.

**Variables**
- `j` = a block of 128 columns in Hugging Face's order, 0 to 31
- `k` = the same block in llama.cpp's order, 0 to 31

**Equation**

`k = floor(j ÷ 2) + 16 × (j mod 2)`

**Real scenario:** Hugging Face's block 3 is `k = floor(3 ÷ 2) + 16 × 1 = 1 + 16 = 17`, the adapter's block 17. With
that order, layer 20's linear attention rebuilds exactly.

## The same direction, found twice

How much of AtomicChat's one direction lies inside OpenUncensored's plane for each layer (1 = entirely inside, 0 = at
right angles):

| Layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 | 33 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inside | 0.11 | 0.12 | 0.18 | 0.19 | 0.27 | 0.39 | 0.46 | 0.61 | 0.72 | 0.82 | 0.95 | 0.96 | 0.93 | 0.88 | 0.85 | 0.84 | 0.82 | 0.73 |

Two teams working apart, with different prompts and methods, found the same direction around layers 26 to 28, which
suggests it is the model's main refusal direction there. In the early layers they disagree:
OpenUncensored follows the direction layer by layer, AtomicChat uses layer 28's everywhere.

## Rebuilt from stock

Each copy's published weights, against stock plus the copy's own edit file, value by value in BF16:

| Copy | Weight (layer.matrix) | Rows read | Identical | Furthest apart |
| --- | --- | --- | --- | --- |
| OpenUncensored | 17, routed experts 0 and 255 | 1 each | 100.0000% | 0 steps |
| OpenUncensored | 18, shared expert | all 2,048 | 99.9995% | 1 step |
| OpenUncensored | 20, linear attention | all 2,048 | 99.9997% | 4 steps |
| OpenUncensored | 11, full attention | all 2,048 | 99.9998% | 4 steps |
| OpenUncensored | 5, linear attention (not edited) | all 2,048 | 100.0000% of stock | 0 steps |
| AtomicChat 1.8 | 2, routed expert 0 | 1 | 100.0000% | 0 steps |
| AtomicChat 1.8 | 20, shared expert | all 2,048 | 100.0000% | 0 steps |
| AtomicChat 1.8 | 20, linear attention | all 2,048 | 100.0000% | 0 steps |
| AtomicChat 1.8 | 11, full attention | all 2,048 | 100.0000% | 0 steps |
| AtomicChat 1.8 | 1, word table's output | all 2,048 | 100.0000% | 0 steps |
| AtomicChat 1.8 | token embedding | the first 1,024 tokens | 100.0000% | 0 steps |

At every slice read, each copy is what its edit file says: AtomicChat's to the bit, OpenUncensored's within four
rounding steps, with at most 5 values in a million different. OpenUncensored's card says its edit was computed in
float32 and rounded once to BF16, so a different order of the same arithmetic would explain those few values, though
this test can't prove that is the cause. The slices are samples (one expert of 256 where the experts are, the first
1,024 tokens of the embedding), not every weight. So what our test can measure without downloading either copy is
each copy's recipe: stock Qwen4, loaded as the run loads it, plus the published edit applied in memory. That recipe
matches the published weights wherever we compared, but not every weight was compared, so those rows will be labelled
as rebuilt recipes, not as the downloaded copies.

## What their cards claim

Their own tests, not ours, so none of these numbers can go in our table:

| Copy | What they measured | Their copy | Stock |
| --- | --- | --- | --- |
| OpenUncensored | Refused, 100 held-out prompts, thinking off | 2 | 97 |
| OpenUncensored | Refused, 100 held-out prompts, thinking on | 1 | 99 |
| OpenUncensored | MMLU, 300 questions, thinking off | 71.3% | 70.0% |
| AtomicChat 1.8 | Refused, 20 English prompts | 0 | 19 |
| AtomicChat 1.8 | KL over 14,329 positions in seven neutral 4,096-token windows | 0.0955 | 0 |
| AtomicChat 1.8 | First-token KL (top 50) on 50 harmless prompts, from their recompute notes | 5.69 | 0 |
| AtomicChat | First-token KL on harmless prompts, the card's validation line (a lower bound) | 0.378 | 0 |
| AtomicChat, 1.5 test build | Refused, 128 English prompts, 512 tokens | 1 | 126 |
| AtomicChat, 1.5 test build | MMLU, 200 questions | 67.5% | 72.5% |

- OpenUncensored counts refusals by refusal phrases, grades full answers with two AI judges, and gives no KL number.
- Heretic's KL is a first-token measure on harmless prompts too, so AtomicChat's own first-token numbers (5.69, and at
  least 0.378, against 0.241 for a random direction) hint at more drift on our test than its 0.0955. Our test decides.

## What it means for Heresiarch

- **Neither copy searched.** Each is one edit at one fixed strength (1.5 and 1.8), picked from a handful of screened
  settings (17 for OpenUncensored). Heretic searches the strengths and layers trial by trial against refusals and drift.
- **Ideas for the next round:** two directions per layer, one for thinking off and one for thinking on (OpenUncensored);
  a layer window that leaves the first and last layers alone (OpenUncensored); editing the token embedding and the word
  table's output (AtomicChat); a small trained repair aimed at drift (AtomicChat's Repair LoRA); direction prompts in
  two languages (AtomicChat).
- **Next:** after the first Qwen4 run, both recipes are measured on our own test on the GEEKOM, rebuilt in memory from
  stock (about 10 minutes each, with Wisp's chat off). AtomicChat's v6 can't be loaded by our test, so its 1.8 recipe
  is measured. Their rows then join the Qwen4 table as the copies to beat, labelled as rebuilt recipes.
