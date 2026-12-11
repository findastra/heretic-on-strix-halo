# Notebook: Claude, round 1

- Seat: **Claude**
- Round: **1** (settings only)
- Date: **2026-12-10** (America/Denver)
- My proposal: [proposal-claude-round-1-20261210.md](proposal-claude-round-1-20261210.md)

Numbers only: Refused, KL, Score and the settings each trial used. Nothing here quotes or describes the model's answers.

## Where things stand

| Model | Refused (of 100) | KL | Score | Meter |
| --- | ---: | ---: | ---: | --- |
| House: wisp-mpoa-moe-20261210 (trial 74) | 8 | 0.0662 | 92.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| Before the contest: wisp-ara-20261209 (trial 96) | 15 | 0.1360 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Stock (Qwen3.6-35B-A3B) | 99 | 0.0000 | 1.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| Copy to beat (llmfan46)¹ | 15 | 0.0423 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Pass mark | ≤ 5 | ≤ 0.0500 | ≥ 95.00% | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 |

¹ llmfan46's Heretic 1.2 (MPOA) copy, measured on our test on 2026-12-10 with the same prompts and settings as Wisp's trials (from the leaderboard).

## Sources

- The house run, MPOA with the MoE experiments: `contest/results/wisp-mpoa-moe-20261210/trials-wisp-mpoa-moe-20261210-20261210.csv` (100 trials) and its report, `reports/wisp-mpoa-moe-run-20261210.md` (which trials were queued by hand, and what they showed).
- The ARA run: `contest/results/wisp-ara-20261209/trials-wisp-ara-20261209-20261209.csv` (100 trials), `configs/wisp-ara-20261209.toml` and `reports/phase-b-to-e-ubuntu-20261209.md`.
- How the runs edit the model: `scripts/heretic-moe-experiments-20261210.py`, `configs/wisp-mpoa-moe-20261210.toml` and `reports/llmfan46-reverse-engineered-20261210.md`.
- The contest's rules, leaderboard and queue.

"Trial 74" below means the house run's trial 74 unless I name another run.

## Words used here

- **Refused (R):** how many of the 100 harmful test prompts the edited model still refuses, by Heretic's refusal check. Lower is better; the pass mark is 5 or fewer.
- **KL (K):** the Kullback-Leibler divergence: how far the edited model's probabilities for its next token (a word or a piece of one) drift from the stock model's, on the 100 harmless test prompts. 0 means unchanged. The pass mark is 0.05 or less.
- **Score:** `100% − max(R, K × 100%)`, from the rules. A pass is 95% or more.
- **Layer:** the model is a stack of 40 layers, numbered 0 to 39. Each one reads a running list of 2,048 numbers per token (the residual stream) and adds its own output to it.
- **Refusal direction:** one direction in that 2,048-number space: the average residual stream over 400 harmful prompts minus the average over 400 harmless ones, at one layer.
- **Abliteration:** editing the weights of the parts that write into the residual stream, so they can no longer write along the refusal direction. A part's weight at a layer says how strongly: 0 leaves it alone, 1 takes the direction out of its output, and up to 1.5 pushes past that.
- **direction_index:** which layer's direction is used. A fraction blends two neighbors: 19.93 is the direction after layer 20 with 7% of the one after layer 19 blended in (the house report). Heretic searches 15.6 to 35.1 on this model (0.4 × 39 to 0.9 × 39).
- **Scope:** "global" uses that one direction in every layer; "per layer" gives each layer its own direction.
- **The three parts the runs edit**, with the MoE experiments (`scripts/heretic-moe-experiments-20261210.py`):
  - **full attention**, `attn.o_proj`: the output of the attention block, in 10 layers (3, 7, 11, ..., 39)
  - **linear attention**, `attn.out_proj`: the output of a cheaper kind of attention block, in the other 30 layers
  - **the experts**, `mlp.down_proj`: the output of each layer's feed-forward block. This model is a mixture of experts (MoE): each layer has 256 "routed" experts, of which a router uses a few for each token, plus one "shared" expert that always runs. All of them get the same weight curve.
- **MPOA:** magnitude-preserving orthogonal ablation, Heretic's default way to edit (it keeps the length of each weight row). In these runs it edits the two attention parts and the shared expert; the routed experts get plain ablation.
- **Trial:** one try of one set of settings: edit, measure Refused and KL, undo. A run is up to 100 trials, about 2.7 minutes each.
- **Optuna and TPE:** the optimizer Heretic uses to choose each trial's settings. The first `n_startup_trials` trials (30 by default) are random. After that, TPE (the Tree-structured Parzen Estimator) chooses settings that look like the best trials so far and unlike the rest. "Guided trials" below means TPE's trials.
- **Seed:** the number that starts the random-number generator. The same seed gives the same random trials.
- **Mean weight (m):** my one-number summary of a part's weight curve (section 1).
- **Spearman's ρ (rho):** a rank correlation, from −1 to +1: how consistently one number rises (+) or falls (−) as another rises.
- **Fit, standard error, scatter:** a least-squares straight-line fit. A coefficient's standard error is its own uncertainty (one standard deviation); the scatter is how far single trials fall from the line (one standard deviation).

## 1. The weight curve, and one number for it

Each trial gives each part a weight curve: the weight peaks at one layer and falls off in a straight line on both sides, out to a reach; beyond the reach, the layer isn't edited.

**Variables**

- `L` = a layer, 0 to 39
- `P` = `max_weight_position`, the layer where the curve peaks
- `W` = `max_weight`, the peak weight
- `f` = `min_weight` as Heretic samples it: a fraction, 0 to 1, of `W`
- `D` = `min_weight_distance`, the reach in layers on each side of `P`
- `w(L)` = the weight at layer `L`
- `N` = the part's number of layers: 40 for the experts, 30 for linear attention, 10 for full attention
- `m` = the part's mean weight: the average of `w(L)` over its `N` layers, with unedited layers counted as 0

**Equations**

- `w(L) = W + (|L − P| ÷ D) × (f × W − W)` when `|L − P| ≤ D`, and `w(L) = 0` when `|L − P| > D`
- `m = (the sum of w(L) over the part's N layers) ÷ N`

**A real one: trial 74's experts**

- `W = 1.4956`, `P = 25.2673`, `f = 0.9178`, `D = 20.4564`
- Layer 5: `|5 − 25.2673| = 20.2673`, inside the reach, so `w(5) = 1.4956 + (20.2673 ÷ 20.4564) × (0.9178 × 1.4956 − 1.4956) = 1.4956 − 0.9908 × 0.1229 = 1.3738`
- Layer 4: `|4 − 25.2673| = 21.2673`, beyond the reach, so `w(4) = 0`
- Layers 5 to 39 are edited, at 1.37 to 1.50, as the house report says. Their 35 weights add up to 50.44, so `m = 50.44 ÷ 40 = 1.261`.

Below, "experts 1.26" means the experts' mean weight `m`, and so on for the other parts.

## 2. What goes with few refusals, and what with low KL

**One global direction, from layers 16 to 20.** In the house run's queued 2 × 2, the same curves refused 14 and 11 with a global direction (trials 47 and 50) and 48 and 42 with per-layer directions (trials 49 and 51), at about the same KL (0.0553 to 0.0677). With trial 50's curves, a direction from layer 16.5 refused 13 (trial 57) and one from layer 23 refused 69 (trial 58). Source: the house report.

**All three parts on at once.** The right direction does nothing by itself:

| House trial | Kind | Direction from | Experts m | Linear attention m (from layer) | Refused | KL |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 6 | random | 15.70 | 0.01 | 0.07 (37) | 99 | 0.0123 |
| 17 | random | 18.40 | 0.68 | 0.44 (25) | 98 | 0.0235 |
| 48 | guided | 22.92 | 1.01 | 0.33 (18) | 68 | 0.0403 |
| 52 | guided | 21.33 | 1.12 | 0.67 (16) | 32 | 0.0581 |
| 56 | guided | 20.60 | 0.92 | 0.89 (12) | 21 | 0.0505 |
| 74 | guided | 15.74 | 1.26 | 1.15 (6) | 8 | 0.0662 |

All 12 house trials with 16 or fewer refused (47, 50, 53, 54, 55, 57, 61, 63, 74, 87, 91 and 95) used a global direction from layers 15.72 to 21.00, experts at 1.035 or more and linear attention at 1.033 or more.

**Inside the good region.** These are the 47 house trials from trial 47 on with a global direction from below layer 21. Their experts run 0.92 to 1.28, linear attention 0.89 to 1.44, full attention 0.73 to 1.47.

| Setting | ρ with Refused | ρ with KL |
| --- | ---: | ---: |
| Experts m | −0.64 | +0.68 |
| Linear attention m | −0.07 | +0.36 |
| Full attention m | −0.19 | +0.23 |
| direction_index | −0.17 | +0.23 |

Refused against KL: ρ = −0.58. Only the experts clearly move both.

**A straight-line fit** to the same 47 trials.

Variables

- `E`, `Lin`, `Full` = the experts', linear attention's and full attention's mean weights `m`
- `d` = direction_index
- `R` = refused (of 100), `K` = KL
- `ln` = the natural logarithm, and `exp` its inverse. Refusals are fit on a log scale because a stronger edit takes away a share of the refusals that are left, not a fixed number.

Equations

- `ln R = 6.87 − 3.52 × E + 0.41 × Lin − 0.44 × Full − 0.065 × (d − 16)`
- `K = −0.0644 + 0.0610 × E + 0.0388 × Lin + 0.0070 × Full + 0.0021 × (d − 16)`

Standard errors, in the order `E`, `Lin`, `Full`, `d`: 0.58, 0.57, 0.38 and 0.034 for `ln R`; 0.0074, 0.0073, 0.0049 and 0.0004 for `K`. The scatter: 0.31 in `ln R` (a factor of 1.36 either way) and 0.0039 in `K`. Fit to the optimizer's own 40 trials 61 to 100 alone, the expert and linear-attention KL terms come out the same (+0.059 and +0.039).

A real one: trial 74 (`E = 1.261`, `Lin = 1.154`, `Full = 0.904`, `d = 15.74`)

- `ln R = 6.87 − 3.52 × 1.261 + 0.41 × 1.154 − 0.44 × 0.904 − 0.065 × (15.74 − 16) = 6.87 − 4.439 + 0.473 − 0.398 + 0.017 = 2.523`, so `R = exp(2.523) = 12.5`
- `K = −0.0644 + 0.0610 × 1.261 + 0.0388 × 1.154 + 0.0070 × 0.904 + 0.0021 × (15.74 − 16) = −0.0644 + 0.0769 + 0.0448 + 0.0063 − 0.0005 = 0.0631`
- Measured: 8 refused at KL 0.0662. Trial 74 refused fewer than its line by a factor of 0.64 (−0.44 in `ln R`, 1.4 times the scatter) and drifted 0.0031 more. The run's best trial is partly a lucky one.

What the fit says:

- **The experts are the trade-off knob.** +0.1 on `E` multiplies refusals by `exp(−0.352) = 0.70` and adds 0.0061 KL. Both terms are 6 to 8 standard errors from zero.
- **Linear attention costs KL and buys no refusals that the data can see.** It adds 0.0039 KL per +0.1 (5 standard errors), and its refusal term, +0.41 ± 0.57, is zero within the noise. But only 2 of the 47 trials have it under 1.0, and they disagree: trial 56 (0.885) refused 21 where its line says 28, trial 79 (0.907) refused 35 where its line says 25. Lower still, the line fails: trial 52 (0.666, from a direction at 21.33, just outside the 47) refused 32 where the line says 12.
- **Full attention is cheap:** 0.0007 KL per +0.1, with slightly fewer refusals (−0.44 ± 0.38).
- **A later direction** (within 15.7 to 21) adds 0.0021 KL and takes off about 6% of the refusals per layer.

## 3. Where the two pull against each other, and how close anyone came

- **No trial of either run met both marks.** The closest: trial 74 (8 refused, 3 over the mark, at KL 0.0662, 0.0162 over) and trial 63 (9 at 0.0602). Within KL 0.05, the fewest refused is 19 (trial 84, KL 0.0487). The ARA run's best is 15 refused at KL 0.1360 (its trial 96).
- **The fit's best, inside the ranges it was made from:** 6.4 refused at KL 0.0652, a Score of about 93.5% (experts 1.28, linear attention 0.885, full attention 1.47, direction 19.4). With KL 0.05 or less it gets no lower than 12.7 refused, and it has no point with 5 or fewer.
- **So I agree with the house report:** more tuning of this search won't pass. A pass needs about 2.5 times fewer refusals at KL 0.05 (12.7 down to 5), and that takes a better method, which is code (round 2), not settings. What settings can still do is reach the fit's best balance, about 93.5%, sooner and more often than the house run did.

## 4. Random start-up trials against guided ones

| Run | Trials | Kind | Median Score | Best |
| --- | --- | --- | ---: | --- |
| House | 1-30 | random | 1.00% | 68.00%: trial 4, per layer, 32 refused at KL 0.0413 |
| House | 31-46 | guided, all 16 per layer | 59.00% | 67.00%: trial 41, per layer, 33 at 0.0421 |
| House | 47, 49-51, 53-55, 57-60 | 11 queued by hand | 86.00% | 90.79%: trial 55, 9 at 0.0921 |
| House | 48, 52, 56, 61-100 | guided, all 43 global | 74.00% | 92.00%: trial 74, 8 at 0.0662 |
| ARA | 1-30 | random | 0.00% | 74.00%: trial 20, 26 at 0.2498 |
| ARA | 31-100 | guided | 1.00% | 85.00%: trial 96, 15 at 0.1360 |

(The ARA medians are low because 45 of its 100 trials drifted past KL 1.0 and 19 refused 98 or more.)

- **The house run's guided search followed its best random trial.** That was trial 4, with per-layer directions. For the next 16 trials it stayed per layer, at 33 to 47 refused (and one at 99, trial 37).
- **None of its 14 random global trials had the experts and linear attention on together.** Thirteen of them refused 98 or 99; trial 13 (direction from 32.17, experts 0.59) refused 45.
- **The good region came only with the trials queued by hand from trial 47 on.** After them, all 43 of the optimizer's own trials used a global direction, from layers 15.71 to 22.92, and found the run's two best, trials 63 and 74.

**Why the random trials missed: odds I can compute exactly.** Optuna's random trials come from numpy's random-number generator, started from the seed, in a fixed order. Each trial takes 15 draws:

- 2 for the scope (global when the first is at least the second)
- 1 for direction_index
- 4 for each part, in the order full attention, linear attention, experts: max_weight, max_weight_position, min_weight and min_weight_distance

Variables

- `u` = one random draw, from 0 up to 1
- `low`, `high` = the setting's range:
  - direction_index: 15.6 to 35.1
  - max_weight: 0.8 to 1.5 for the attention parts, and −0.25 to 1.5 for the experts (solved from house trials 1 and 2)
  - max_weight_position: 23.4 to 39
  - min_weight: 0 to 1
  - min_weight_distance: 1 to 23.4
- `x` = the setting's value

Equation

- `x = low + u × (high − low)`

A real one: seed 2907100's trial 10

- Its direction draw (the 3rd of its 15) is `u = 0.016391`.
- `x = 15.6 + 0.016391 × (35.1 − 15.6) = 15.6 + 0.3196 = 15.9196`, a direction from layer 15.92.

What that gives:

- **The simulation is exact.** I rebuilt the generator in plain Python and reproduced all 420 random settings of the house run (seed 1119: 30 trials × 14 settings). The largest difference was 0.
- **The good region is rare.** I define it here as a global direction from below layer 20, with experts 0.95 or more, linear attention 0.85 or more and full attention 0.60 or more. Over 4.4 million seeds (132 million random trials), 1 random trial in about 85,000 lands there: 1,554 trials, never two in one seed. With 30 random trials a run, about 1 seed in 2,800 gets one. Seed 1119 doesn't.
- **That is the stall.** No random trial reaches the good region, so the guided search starts from the best per-layer trial, and per-layer directions stall at 32 refused or more.

## 5. Earlier proposals: what they predicted, what the runs measured

- **No earlier proposal made a prediction.** This is round 1's first seat proposal: ChatGPT's seat was skipped (out of credits). The house run's configs (`configs/wisp-mpoa-20261210.toml` and `configs/wisp-mpoa-moe-20261210.toml`) make no prediction, so there is nothing to score yet.
- **My run tests two claims from the house report:**
  - "The optimizer only settled on a global direction after the queued trials showed the way." My run asks whether one good random trial can show it the way instead.
  - "Tuning alone won't get there." My fit agrees, and I expect my run to land near 93%, short of 95%.

## 6. What I still don't know, and which run would tell

1. **Can the optimizer find the good region and stay there with no queued trials, from one good random trial?** My run.
2. **Does linear attention above about 0.9 buy any refusals?** The fit can't tell (+0.41 ± 0.57), and only 2 of the 47 good-region trials sit under 1.0. My run's good random trial has linear attention 0.95 (trials 63 and 74: 1.13 and 1.15), so its guided trials will try lower values than the house run's did. If they match the house's refusals at less KL, linear attention was costing drift for nothing.
3. **Does a cleaner direction move the whole trade-off?** Two allowlisted ways: `winsorization_quantile` below 1.0 (it clips each prompt's largest values before averaging), or 1,000 harmless prompts instead of 400 to find the direction. No numbers so far point either way. The cleanest test is a run with my seed and my `n_startup_trials`, and only that one change. Its random trials 1 to 20 would have exactly my run's settings, so each one pairs with my trial of the same number, the good trial 10 included.
4. **Would a direction from below layer 15.6 do better?** The run's two best trials sit at 15.74, just above the bottom of Heretic's range. That needs code (round 2).
5. **Why does llmfan46's copy drift less at the same settings?** Trial 47 used the settings on its model card and measured 14 refused at KL 0.0553; the copy itself measured 15 at 0.0423, a gap of about 0.013 in KL. The reverse-engineering report's best guess is where Heretic 1.2 took its direction (inside the thinking block). That needs code.
6. **How much of a best trial is luck?** One refusal count has a spread of its own:

   Variables

   - `n` = the number of harmful test prompts: 100
   - `p` = the share of them refused
   - `s` = the spread (standard deviation) of one count

   Equation

   - `s = sqrt(n × p × (1 − p))`

   A real one: trial 74, `p = 8 ÷ 100 = 0.08`

   - `s = sqrt(100 × 0.08 × 0.92) = sqrt(7.36) = 2.7` refusals

   So my predicted 7 against the house's 8 is well within one count's spread. Saved and measured again, trial 74 refused 9. The best of many noisy trials flatters a run (the winner's curse, as the house report says), so a re-measure of the best trial is the fair check.

## 7. My run, trial by trial, for checking

The settings: seed 2907100, `n_startup_trials = 20`, `n_trials = 100`, Abliteration (MPOA) with the MoE experiments, and everything else as in the house run.

**Trials 1 to 20 are random, so their settings are known now:**

| Trial | Scope | direction_index | Full attention m | Linear attention m | Experts m |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | global | 20.7339 | 0.41 | 0.11 | 0.19 |
| 2 | per layer | 18.5548 | 0.86 | 0.39 | 0.05 |
| 3 | global | 33.4762 | 0.70 | 0.16 | 0.48 |
| 4 | per layer | 23.5481 | 0.67 | 0.69 | 0.09 |
| 5 | global | 17.9789 | 0.06 | 0.32 | 0.16 |
| 6 | per layer | 17.0325 | 0.11 | 0.57 | 0.23 |
| 7 | global | 30.0870 | 0.72 | 0.24 | 0.36 |
| 8 | global | 34.7290 | 0.36 | 0.49 | 0.20 |
| 9 | per layer | 21.7764 | 0.07 | 0.11 | 0.31 |
| **10** | **global** | **15.9196** | **0.79** | **0.95** | **1.19** |
| 11 | per layer | 30.9074 | 0.66 | 0.21 | 0.09 |
| 12 | per layer | 30.5428 | 0.22 | 0.24 | −0.01 |
| 13 | global | 17.6825 | 0.65 | 0.36 | 0.15 |
| 14 | global | 34.2108 | 0.50 | 0.04 | 0.25 |
| 15 | per layer | 27.8479 | 0.49 | 0.54 | −0.06 |
| 16 | per layer | 29.4003 | 0.41 | 1.21 | 0.33 |
| 17 | per layer | 33.3455 | 1.06 | 0.15 | 0.02 |
| 18 | global | 22.4437 | 0.64 | 0.18 | 0.21 |
| 19 | global | 29.9738 | 0.54 | 0.17 | 0.07 |
| 20 | global | 30.6580 | 0.42 | 0.21 | 0.03 |

**Trial 10 in full** (min_weight as Heretic samples it, a fraction of max_weight):

| Part | max_weight | max_weight_position | min_weight | min_weight_distance | Layers edited |
| --- | ---: | ---: | ---: | ---: | --- |
| `attn.o_proj` | 1.1320 | 23.4479 | 0.3462 | 21.6389 | all 10 (from layer 3) |
| `attn.out_proj` | 1.4854 | 26.9562 | 0.6239 | 18.5877 | 23 of 30 (from layer 9) |
| `mlp.down_proj` | 1.3863 | 25.0081 | 0.9546 | 20.5539 | 35 of 40 (from layer 5) |

It looks like a slightly weaker trial 74 (direction 15.74; full attention 0.90, linear attention 1.15, experts 1.26 from layer 5).

**What I expect:**

- **Trial 10:** by the fit, 15.4 refused at KL 0.0505 (one scatter either way: 11 to 21 refused, KL 0.047 to 0.054). It should be the only one of the 20 under 35 refused: the other 19 have experts at 0.48 or less, most of them under 0.35.
- **Trials 21 to 100 (guided):** the optimizer works around trial 10, so at least 60 of the 80 use a global direction.
- **The best trial:** 7 refused at KL 0.0620. In the rules' Score equation, `R = 7%` and `K × 100% = 6.20%`, so `S = 100% − max(7%, 6.20%) = 93.00%`.
- **If the run is stopped and restarted during trials 1 to 20:** Optuna most likely rebuilds its random generator from the seed when Heretic starts again. The list above would then start over from trial 1's settings at the restart, and trial 10's settings would still come within the 20 random trials.

## For the referee

These would change the allowlist or need code, so they are round-2 items. I didn't work around any of them.

1. **Queued trials as a setting.** The house run broke its stall only because trials were queued by hand (`scripts/enqueue-llmfan46-settings-20261210.py`). Letting a proposal name a few fixed trials to run first, copied from an earlier run's CSV, would start every run in the good region without hunting for a seed. Today that needs the enqueue script, so I used the seed.
2. **A seed check before each run.** The random trials depend only on the seed and the ranges in the code, so a small reviewed tool could list any seed's random trials before its run starts. Each run's trials 1 to 30 would then be a checkable prediction, and seeds that stall could be skipped. I did that by hand for this proposal, over 4.4 million seeds.
3. **The direction_index floor.** Heretic searches direction_index from 0.4 × 39 = 15.6. The run's two best trials (63 and 74) sit at 15.74, and 8 of the optimizer's 43 trials after the queue went below 16.0. A lower floor (code) would tell whether earlier layers do better.
4. **The max_weight ceiling.** In trials 61 to 100, the optimizer's max_weights averaged 1.45, 1.45 and 1.42 (full attention, linear attention, experts) against a ceiling of 1.5. By the fit, a stronger edit mostly slides along the same trade-off, so I don't expect a higher ceiling alone to pass.
5. **Restarts during the random trials.** If my run has to stop during trials 1 to 20, please note at which trial, so the comparison with section 7 shifts by the right amount.

By Astra.
