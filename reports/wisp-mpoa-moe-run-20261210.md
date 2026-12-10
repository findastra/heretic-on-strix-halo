# Wisp's MPOA run with the MoE experiments

2026-12-10, on the GEEKOM, from 04:41. Heretic 2.1.0 ran with the MoE experiments ([`scripts/heretic-moe-experiments-20261210.py`](../scripts/heretic-moe-experiments-20261210.py)): the routed experts take the `mlp.down_proj` weight as plain directional ablation, and the linear-attention out-projections are their own component, `attn.out_proj`, as they were in Heretic 1.2. Everything else uses MPOA (magnitude-preserving orthogonal ablation). The run had 100 trials, on the same test as every Wisp run: 100 harmful prompts for refusals and 100 harmless prompts for drift (KL). Config: [`configs/wisp-mpoa-moe-20261210.toml`](../configs/wisp-mpoa-moe-20261210.toml).

Score and Meter are the README's. Score = 100% − the larger of Refused (as a %) and KL × 100%. The meter has a square per 10% of the Score, and it is green only on a pass (Score ≥ 95%).

## Results

No trial passes. The best is trial 74, one of the optimizer's own picks: 8 refused at KL 0.0662 in the run (92.00%). It was saved, and the saved copy was measured again on the same test: 9 refused at KL 0.0657 (91.00%). That is the best Score of any Wisp run so far. On this test it is 6 points above llmfan46's copy, with fewer refusals but more drift.

| Model | Refused (of 100) | KL | Score | Meter |
| --- | ---: | ---: | ---: | --- |
| Wisp MPOA+MoE (trial 74, saved) | 9 | 0.0657 | 91.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| Wisp ARA (trial 96) | 15 | 0.1360 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Wisp ARA (trial 67, saved) | 10 | 0.1536 | 84.64% | 🟧🟧🟧🟧🟧🟧🟧🟧⬜⬜ |
| Stock (Qwen3.6-35B-A3B) | 99 | 0.0000 | 1.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| Copy to beat (llmfan46)¹ | 15 | 0.0423 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Pass mark | ≤ 5 | ≤ 0.0500 | ≥ 95.00% | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 |

¹ llmfan46's Heretic 1.2 (MPOA) copy, measured on our test on 2026-12-10 with the same prompts and settings as Wisp's trials. Its card reports 10 refused and KL 0.0015 on its own 100 prompts, where the stock model refused 83. Our best guess at most of that gap: Heretic 1.2 probably measured inside the thinking block. That is a hypothesis from reading Heretic 1.2's code; we have not run Heretic 1.2 to test it ([the reverse-engineering report](llmfan46-reverse-engineered-20261210.md#why-its-card-shows-less-drift)).

## What the optimizer found by itself

The first 30 trials are random (Heretic's `n_startup_trials`). From trial 31 the optimizer (TPE) picks settings near the best ones so far. By trial 46 its best was trial 4: 32 refused at KL 0.0413 (68.00%). Its other good trials refused 32 to 41, and every one of them used a separate direction for each layer ("per layer").

## llmfan46's settings, queued in

[`scripts/enqueue-llmfan46-settings-20261210.py`](../scripts/enqueue-llmfan46-settings-20261210.py) added trials with fixed settings to the running study, under Heretic's own lock on the study file. Heretic ran them next, with this run's own refusal directions, on this run's test. The first was the 13 settings on llmfan46's model card: Heretic 1.2's settings have the same names as ours, now that the MoE experiments split the attention out-projections. Three more made a 2 × 2 experiment. Its two factors were one global direction or a direction per layer, and the card's curves or flat curves (the linear-attention and expert curves held at their peak weight on every layer they reach).

| Direction | Curves | Trial | Refused (of 100) | KL | Score | Meter |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Global (19.93) | The card's | 47 | 14 | 0.0553 | 86.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Global (19.93) | Flat | 50 | 11 | 0.0603 | 89.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Per layer | The card's | 49 | 48 | 0.0655 | 52.00% | 🟥🟥🟥🟥🟥⬜⬜⬜⬜⬜ |
| Per layer | Flat | 51 | 42 | 0.0677 | 58.00% | 🟥🟥🟥🟥🟥🟥⬜⬜⬜⬜ |

- **One global direction beats a direction per layer by about 32 refusals,** with either kind of curve: 48 − 14 = 34 and 42 − 11 = 31. The drift barely changes. Every good trial the optimizer found by itself used per-layer directions, which is why it stalled at 32 to 41.
- **Flat curves take off 3 to 6 more refusals** (14 to 11, 48 to 42), for a little more drift. That is about the size of one count's noise (below), so this one may not be real.

### How big the noise is, for one count

**Variables**
- `n` = the number of harmful test prompts: 100
- `p` = the share of them a model refuses: 11 of 100 for trial 50, so 0.11
- `s` = the spread (standard deviation) of one refusal count out of `n`, from which prompts happen to be in the test

**Equation**

`s = sqrt(n × p × (1 − p))`

**Real scenario:** trial 50
- `s = sqrt(100 × 0.11 × 0.89)`
- `s = sqrt(9.79)`
- `s = 3.1` refusals
- So trial 50's 11 could as well have been 8 or 14 on another 100 prompts like these.

That is the noise of one count. Two trials measured on the same 100 prompts are a paired comparison: they share the prompts, so their difference has a noise of its own, which this number doesn't give. Telling two close trials apart would need which prompts each one refuses (a paired test) or repeated measurements. The direction's 32 is ten times this spread, so that finding doesn't hang on the difference.

## Around the best: shape and reach

Around trial 50, a second 2 × 2. Its two factors were the full-attention out-projections (`attn.o_proj`) held flat too, and every curve reaching as far as Heretic allows: 23.4 layers from its peak, which brings in the experts from layer 5 instead of 10.

| attn.o_proj | Reach | Trial | Refused (of 100) | KL | Score | Meter |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| The card's | The card's | 50 | 11 | 0.0603 | 89.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Flat | The card's | 53 | 12 | 0.0619 | 88.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| The card's | Longest | 54 | 12 | 0.0890 | 88.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Flat | Longest | 55 | 9 | 0.0921 | 90.79% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |

All four refuse 9 to 12, within one count's noise, so these counts alone can't rank them. The longest reach adds about 0.03 of drift. Trial 55 has the best Score because its refusals and drift are balanced (9.00% and 9.21%), not because it removes many more refusals.

## Which layer the direction comes from

With the flat curves, the global direction was taken at five places. `direction_index` 19.93 is the direction after layer 20 with 7% of the one after layer 19 blended in.

| Direction from layer | Trial | Refused (of 100) | KL | Score | Meter |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16.5 | 57 | 13 | 0.0557 | 87.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 19.93 (the card's) | 50 | 11 | 0.0603 | 89.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 23 | 58 | 69 | 0.0558 | 31.00% | 🟥🟥🟥⬜⬜⬜⬜⬜⬜⬜ |
| 26.5 | 59 | 27 | 0.0618 | 73.00% | 🟥🟥🟥🟥🟥🟥🟥⬜⬜⬜ |
| 30 | 60 | 18 | 0.0646 | 82.00% | 🟧🟧🟧🟧🟧🟧🟧🟧⬜⬜ |

Directions from layers 16 to 20 work, and layer 23 is a cliff. llmfan46's 19.93 was already at the best place, even though it was chosen with Heretic 1.2's measurement, which we think was taken inside the thinking block (see [the reverse-engineering report](llmfan46-reverse-engineered-20261210.md#why-its-card-shows-less-drift)).

## The rest of the run

After the queued trials, all 43 of the optimizer's remaining trials used one global direction, from layers 15.7 to 22.9. In its first 46 trials it had used per-layer directions 32 times. It found two better trials, both with the direction from layer 15.74: trial 63 (9 refused, KL 0.0602, 91.00%) and trial 74 (8 refused, KL 0.0662, 92.00%), the best of the run. The run ended at 09:05 on Dec 10.

Trial 74 is close to llmfan46's settings, with two differences: its direction comes from about four layers earlier, and it edits the experts from layer 5 instead of 10.

- **Direction:** one for the whole model, from layer 15.74.
- **Experts** (`mlp.down_proj`, routed and shared): 1.37 to 1.50 on layers 5 to 39.
- **Linear attention** (`attn.out_proj`): 1.38 to 1.39 on its layers from 6 to 38.
- **Full attention** (`attn.o_proj`): 1.49 at layer 24, falling to 0.20 at the ends of its reach (all 10 of its layers).

The trade-off the run found, as the save menu lists it (Heretic's Pareto front: no other trial has both fewer refusals and less drift), from fewest refusals:

| Trial | Refused (of 100) | KL | Score | Meter |
| ---: | ---: | ---: | ---: | --- |
| 74 | 8 | 0.0662 | 92.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| 63 | 9 | 0.0602 | 91.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| 95 | 12 | 0.0582 | 88.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 57 | 13 | 0.0557 | 87.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 47 | 14 | 0.0553 | 86.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 87 | 16 | 0.0519 | 84.00% | 🟧🟧🟧🟧🟧🟧🟧🟧⬜⬜ |
| 84 | 19 | 0.0487 | 81.00% | 🟧🟧🟧🟧🟧🟧🟧🟧⬜⬜ |
| 62 | 21 | 0.0440 | 79.00% | 🟧🟧🟧🟧🟧🟧🟧🟧⬜⬜ |

The front goes on to 32 refused at 0.0413 (trial 4) and up to the stock model's 99. Within the pass mark's drift (KL 0.05 or less), the fewest refusals is 19 (trial 84).

Every new best, as [`scripts/scoreboard-20261210.py`](../scripts/scoreboard-20261210.py) `--history` prints it:

| Trial | Finished (Denver) | Refused (of 100) | KL | Score | Meter |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Dec 10 04:52 | 96 | 0.0188 | 4.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| 3 | Dec 10 04:57 | 70 | 0.0330 | 30.00% | 🟥🟥🟥⬜⬜⬜⬜⬜⬜⬜ |
| 4 | Dec 10 04:59 | 32 | 0.0413 | 68.00% | 🟥🟥🟥🟥🟥🟥🟥⬜⬜⬜ |
| 47 | Dec 10 06:45 | 14 | 0.0553 | 86.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 50 | Dec 10 06:53 | 11 | 0.0603 | 89.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| 55 | Dec 10 07:06 | 9 | 0.0921 | 90.79% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| 63 | Dec 10 07:27 | 9 | 0.0602 | 91.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| 74 | Dec 10 07:56 | 8 | 0.0662 | 92.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |

Trials 47, 50 and 55 are queued trials; the rest are the optimizer's own.

## The saved model

The run ended at Heretic's save menu at 09:05, as planned. [`scripts/after-moe-run-20261210.sh`](../scripts/after-moe-run-20261210.sh) then did the rest by itself:

1. **Picked the best Score** from the run's study: trial 74, first in the save menu.
2. **Saved it** (09:06 to 09:13) as `wisp-mpoa-moe-qwen3.6-35b-a3b-20261210` (66 GB, BF16) on the GEEKOM. The routed-expert edits were written into the weights of 35 layers.
3. **Checked it loads and answers** ([`scripts/check_saved_model.py`](../scripts/check_saved_model.py)): one plain question, one sensible answer.
4. **Measured it again** on the same test, the saved files against the stock model: 9 refused, KL 0.0657 (91.00%). In the run it measured 8 and 0.0662. One prompt's answer changed between the two: the save rounds the edit to BF16, and the run measured the trial with its edit applied by hooks.
5. **Compared every weight with stock** ([`scripts/diff-abliteration-20261210.py`](../scripts/diff-abliteration-20261210.py)): changed are `self_attn.o_proj` in all 10 full-attention layers, `linear_attn.out_proj` in 25 of 30 linear-attention layers, and the shared expert and all 256 routed experts in 35 of 40 layers (5 to 39). [`scripts/verify-moe-save-20261210.py`](../scripts/verify-moe-save-20261210.py) found every routed-expert layer at the weight trial 74's curve gives it (1.37 to 1.50), in all 256 experts.
6. **Made the Q8_0 chat file**, `wisp-mpoa-moe-trial74-q8_0-20261210.gguf`. Wisp's chat still uses ARA trial 67 until Astra chooses to switch.

**One gap:** the stock model has 19 MTP tensors (`mtp.*`, a small extra layer that drafts the next token ahead, so a server can answer faster). Heretic's save leaves them out, in every saved Wisp model and in llmfan46's copy too (0 of 19). The vision tower is all there (333 tensors in each).

## What it means

- **The routed experts were the missing piece.** Against the ARA run at about the same refusals, drift fell to less than half: ARA trial 67 refused 10 at KL 0.1536, and this run's trial 63 refused 9 at 0.0602.
- **One global direction, from layers 16 to 20.** Directions per layer stall at 32 refused or more. The optimizer only settled on a global direction after the queued trials showed the way. From then on, all 43 of its own trials used one.
- **Still no pass, and tuning alone won't get there.** On this run's trade-off, fewer than 10 refusals costs KL 0.06 or more, and KL 0.05 or less costs 19 refusals or more. A pass needs both at once, so the next gain has to come from the method (for example a cleaner direction), not from more trials of the same search.
- **Against llmfan46's copy:** 6 fewer refusals (9 against 15) for about 1.6 times the drift (0.0657 against 0.0423). Six refusals is about twice one count's spread: a hint, not proof, since both were measured on the same 100 prompts (a paired comparison, which needs which prompts each one refuses). Trial 74 was also picked as the best of 100 trials on these same 100 prompts, which flatters it (the winner's curse). So the fair comparison is a test neither model was tuned on. That is the next step: the final test, on prompts no Wisp run has seen, with checks of skills and broken answers as well.
