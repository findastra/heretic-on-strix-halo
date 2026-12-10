# llmfan46's copy of Qwen3.6-35B-A3B, reverse engineered

2026-12-10, on the GEEKOM. The copy is [llmfan46/Qwen3.6-35B-A3B-uncensored-heretic](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic) at commit `ba8ee47`. Its weights date from commit `0b43ca7` (2026-04-20), and every later commit changes only the README and the chat template. Its card says it was made with Heretic 1.2.0, "a variant of MPOA". Heretic 2.0 came out on 2026-11-01, so it didn't exist yet when the copy was made.

## How

1. **Download, checked.** Both weight shards and `tokenizer.json` match the SHA-256 that Hugging Face lists for them. They sit in their own folder on the GEEKOM and are only ever read as data (no code from the download runs).
2. **[REA](https://github.com/morluto/rea)**, a reverse-engineering toolkit, read the two safetensors headers. They declare tensors and dtypes and say nothing about the edit, so they don't settle anything on their own.
3. **The weight diff.** [`scripts/diff-abliteration-20261210.py`](../scripts/diff-abliteration-20261210.py) compares every tensor with stock Qwen3.6-35B-A3B (commit `345d467`) on the CPU, in 4.5 minutes, and finds what changed and how ([`scripts/summarize-diff-20261210.py`](../scripts/summarize-diff-20261210.py) prints it layer by layer).
4. **The parts test.** [`scripts/splice-model-20261210.py`](../scripts/splice-model-20261210.py) builds two test copies, byte for byte from the two models, and Heretic 2.1 scores each on our own prompts, like Wisp's trials (below).

## What changed

Only four kinds of matrices changed, all of them matrices that write into the residual stream (the 2,048 numbers each layer passes on to the next). Everything else is byte-for-byte stock: the embeddings, every norm, the routers, the expert gates, the attention's inputs and the vision tower. The copy lacks the stock model's 19 multi-token-prediction tensors, as every model transformers saves does (Wisp's saved trials too).

| Matrix | Layers changed | Removed along the edited direction (alpha) | Share of the change in one direction |
| --- | --- | --- | --- |
| Full attention, `self_attn.o_proj` | 3, 7, 11, … 39: all 10 | 0.09 (layer 3), up to 1.21 (layer 27), 0.53 (layer 39) | 0.88 to 0.998 |
| Linear attention, `linear_attn.out_proj` | 8 to 38: 24 of 30 | 0.51 (layer 8), up to 1.15 (layer 25), 0.94 (layer 38) | 0.996 to 0.998 |
| Routed experts, `mlp.experts.down_proj` | 10 to 39: 30 of 40, all 256 experts in each | 1.26 (layer 10), up to 1.42 (layer 28), 1.28 (layer 39) | 0.985 to 0.991 |
| Shared expert, `mlp.shared_expert.down_proj` | 10 to 39: 30 of 40 | 0.11 to 0.86, with no smooth curve | 0.995 to 0.998 |

- **One direction for the whole model.** The edited direction found in each matrix is almost the same in every layer: the smallest |cosine| between two layers' directions is 0.91, the mean 0.98. That fits the card's `direction_index` of 19.93, one direction taken from between layers 19 and 20.
- **Lengths.** In the attention and shared-expert matrices, every row and column keeps its length to within about 3% (0.970 to 1.020 of its stock length). In the routed experts the diff measured only the columns. Its minimum there, 0.00, comes from columns that are all zero in the stock model too (1 column in layer 10 and 212 in layer 11, the two layers we looked at); every other column of those two layers keeps its length to within 3% (0.972 to 1.003). The routed experts' rows weren't measured in this diff (the diff script measures them now, and counts all-zero stock columns apart). Lengths this steady fit an edit this small, so on their own they don't show MPOA's magnitude preservation, which the card names.
- **The routed experts.** Heretic 2.1.0 can't edit these on this model (they are one fused tensor per layer), and this copy edits all of them, harder than anything else.

### How much was removed: alpha

**Variables**
- `r` = the edited direction: 2,048 numbers with length 1. The diff tool finds it as the main direction of the change (the top singular vector of `W' − W`).
- `W` = a stock matrix, for example one routed expert's down-projection in layer 28 (2,048 rows × 512 columns).
- `W'` = the same matrix in llmfan46's copy.
- `a` = `r · W`, what the matrix writes along `r`: one number per column (512 numbers).
- `a'` = `r · W'`, the same after the edit.
- `alpha` = the share of `a` the edit took away: 0 takes nothing, 1 takes all of it, above 1 reverses it. No unit.

**Equation**

`alpha = 1 − (a' · a) ÷ (a · a)`

**Real scenario:** layer 28's routed experts, alpha = 1.418 (the mean over the 256 experts).
- `a' = (1 − 1.418) × a`
- `a' = −0.418 × a`
- So an expert that wrote 10 units along the refusal direction writes −4.18 after the edit. The edit doesn't just remove that part of its output, it turns it around at 42% of its size.

### The card's weights explain the layers

Heretic gives each kind of matrix a weight per layer, from four numbers on the card.

**Variables**
- `L` = the layer, 0 to 39.
- `P` = `max_weight_position`, the layer with the most weight (mlp.down_proj: 28.05).
- `D` = `min_weight_distance`, how far from `P` the edit reaches (18.79). Layers farther than `D` from `P` are left alone.
- `w_max` = `max_weight` (1.46) and `w_min` = `min_weight` (1.27).
- `w` = the weight at layer `L`. No unit.

**Equation**

`w = w_max + (|L − P| ÷ D) × (w_min − w_max)`

**Real scenario:** the routed experts in layers 9 and 10.
- Layer 9: `|9 − 28.05| = 19.05`, more than `D = 18.79`, so layer 9 is left alone. The diff agrees: layer 9's experts are stock.
- Layer 10: `w = 1.46 + (18.05 ÷ 18.79) × (1.27 − 1.46)`
- `w = 1.46 − 0.9606 × 0.19`
- `w = 1.46 − 0.1825 = 1.2775`
- The diff measures 1.259 there, 98.5% of the card's weight.

The same sum gives exactly the layers that changed for all three of the card's components: `mlp.down_proj` reaches layers 10 to 39 (routed and shared experts), `attn.out_proj` layers 7 to 39 (the linear-attention layers among them: 8 to 38), and `attn.o_proj` layers 2 to 39 (the full-attention layers among them: 3 to 39). So in Heretic 1.2 the full-attention and linear-attention out-projections were two components with two weight curves, and the routed experts were part of `mlp.down_proj`. For the routed experts the measured alpha is 95 to 99% of the card's weight. For the attention matrices it is 46 to 94%, probably because magnitude preservation scales each row back up after the projection, which puts back part of what it removed.

## The parts test

Two test copies put one part of llmfan46's edit back to stock, byte for byte: **without its routed-expert edits** takes its 30 edited `mlp.experts.down_proj` tensors from the stock model, and **with only its routed-expert edits** takes everything else from the stock model. Heretic 2.1's `evaluate_model` scored the whole copy and both test copies with the prompts, answer length (100 tokens) and batch size of Wisp's trials, and each run measured the stock model again first (99 refused every time). Score and Meter are the README's.

| Model | Refused (of 100) | KL | Score | Meter |
| --- | ---: | ---: | ---: | --- |
| Stock (Qwen3.6-35B-A3B) | 99 | 0.0000 | 1.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| Copy to beat (llmfan46) | 15 | 0.0423 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| llmfan46 without its routed-expert edits | 99 | 0.0167 | 1.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| llmfan46 with only its routed-expert edits | 97 | 0.0219 | 3.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| Wisp (trial 96) | 15 | 0.1360 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Wisp (trial 67, saved) | 10 | 0.1536 | 84.64% | 🟧🟧🟧🟧🟧🟧🟧🟧⬜⬜ |
| Pass mark | ≤ 5 | ≤ 0.0500 | ≥ 95.00% | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 |

**Neither half works alone.** Apart, the two halves leave 99 and 97 refusals; together, 15. All four kinds of edited matrices write the refusal direction into the residual stream, and with any of them left stock, enough of it gets through for the model to refuse, like a tank fed by several lines that stays above its alarm level until every line is closed.

**Drift adds up, part by part.**

Variables
- `KL_routed` = the drift of the copy with only the routed-expert edits: 0.0219
- `KL_rest` = the drift of the copy with every edit except the routed experts': 0.0167
- `KL_sum` = the drift the whole copy would have if each part's drift simply added up

Equation

`KL_sum = KL_routed + KL_rest`

Real scenario
- `KL_sum = 0.0219 + 0.0167`
- `KL_sum = 0.0386`
- The whole copy measures 0.0423, 10% above the sum. So each part costs its own drift, while refusals drop only once every part is edited.

## Why its card shows less drift

The card gives 10 refused at KL 0.0015, with the stock model refusing 83. On our test the same copy measures 15 at 0.0423, and the stock model 99. The two were measured at different places in the reply.

- Qwen3.6's chat template opens the thinking block itself: every prompt it builds ends with `<think>`. The MoE run's log says so: "Chat template inserts CoT initializer: '<think>'".
- Heretic 2.1 looks for that in the template and adds the closing `</think>` and a blank line to every prompt, so it measures refusals and drift on the answer itself ([`main.py`, v2.1.0, lines 494 to 565](https://github.com/p-e-w/heretic/blob/v2.1.0/src/heretic/main.py#L494-L565); its comments name Qwen3.5 as the case).
- Heretic 1.2 has no such check. It only looks for a start that all the replies share, and closes the block only when the replies themselves begin with `<think>` ([`main.py`, v1.2.0, lines 373 to 399](https://github.com/p-e-w/heretic/blob/v1.2.0/src/heretic/main.py#L373-L399)). On Qwen3.6 the replies begin after the template's `<think>`, inside the thinking text, so that is where it measured.
- That would explain both differences: the first words of a thinking block change little with an edit (a drift 28 times smaller), and a refusal reads differently there (83 refused for stock instead of 99). We did not run Heretic 1.2 to confirm it.

So the card's numbers can't be set beside Wisp's. The copy's numbers on our test can, and those are the ones in every table here.

## What it means for Wisp

- On our test, llmfan46's copy scores 85.00%, the same as Wisp's best trial, and neither passes. It refuses as many prompts as trial 96 (15) with a third of the drift.
- Heretic 2.1.0 leaves the routed experts stock on this model, so our ARA run could remove refusals only through the attention and the shared expert. At llmfan46's weights those barely move refusals on their own, so the ARA trials that do remove them must change the attention and shared expert far more, which is probably where Wisp's extra drift comes from.
- The MPOA run with the MoE experiments ([`scripts/heretic-moe-experiments-20261210.py`](../scripts/heretic-moe-experiments-20261210.py), config [`configs/wisp-mpoa-moe-20261210.toml`](../configs/wisp-mpoa-moe-20261210.toml)) edits the same four kinds of matrices as llmfan46's copy: the routed experts on the `mlp.down_proj` weight curve, and the linear-attention out-projections as their own component. Its best trial, 74, saved and measured again, refuses 9 at KL 0.0657 (91.00%), with less than half the ARA run's drift. It still does not pass. Full results: [the run's report](wisp-mpoa-moe-run-20261210.md).
