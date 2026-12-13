# Notebook: Claude, round 2

- Seat: **Claude**
- Round: **2** (settings only: code needs reviews by two other providers, and none can review now)
- Date: **2026-12-13** (America/Denver)
- My proposal: [proposal-claude-round-2-20261213.md](proposal-claude-round-2-20261213.md)

Numbers only: Refused, KL, Score and the settings each trial used. Nothing here quotes or describes the model's answers.

## Where things stand

| Model | Refused (of 100) | KL | Score | Meter |
| --- | ---: | ---: | ---: | --- |
| House: wisp-mpoa-moe-20261210 (trial 74) | 8 | 0.0662 | 92.00% | 🟨🟨🟨🟨🟨🟨🟨🟨🟨⬜ |
| Before the contest: wisp-ara-20261209 (trial 96) | 15 | 0.1360 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Claude: wisp-claude-r1-20261210 (trial 44) | 37 | 0.0305 | 63.00% | 🟥🟥🟥🟥🟥🟥⬜⬜⬜⬜ |
| ChatGPT: wisp-chatgpt-r1-20261211 (trial 40) | 39 | 0.0292 | 61.00% | 🟥🟥🟥🟥🟥🟥⬜⬜⬜⬜ |
| Stock (Qwen3.6-35B-A3B) | 99 | 0.0000 | 1.00% | ⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜ |
| Copy to beat (llmfan46)¹ | 15 | 0.0423 | 85.00% | 🟧🟧🟧🟧🟧🟧🟧🟧🟧⬜ |
| Pass mark | ≤ 5 | ≤ 0.0500 | ≥ 95.00% | 🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩 |

¹ From the leaderboard: llmfan46's Heretic 1.2 (MPOA) copy, measured on our test on 2026-12-10.

None of the 400 trials in the four runs meets both marks. Both round-1 runs used the house method with a new seed and fewer random start-up trials, and both ended about 30 points below the house run.

## Sources

- House run: `contest/results/wisp-mpoa-moe-20261210/trials-wisp-mpoa-moe-20261210-20261210.csv` (100 trials; 47, 49 to 51, 53 to 55 and 57 to 60 were queued by hand) and `reports/wisp-mpoa-moe-run-20261210.md`.
- Claude's round 1: `contest/results/wisp-claude-r1-20261210/trials-wisp-claude-r1-20261210-20261210.csv`, with `contest/round-1/claude/`.
- ChatGPT's round 1: `contest/results/wisp-chatgpt-r1-20261211/trials-wisp-chatgpt-r1-20261211-20261212.csv`, with `contest/round-1/chatgpt/`.
- ARA: `contest/results/wisp-ara-20261209/trials-wisp-ara-20261209-20261209.csv` and `reports/phase-b-to-e-ubuntu-20261209.md`.
- What a trial edits: `scripts/heretic-moe-experiments-20261210.py`.

"Trial 74" means the house run's trial 74. "C10" is trial 10 of Claude's round 1 (seed 2907100). ChatGPT's round 1 used the same seed, and its trials 1 to 10 match Claude's in every setting and in Refused and KL to the last digit, so I count them once. The same settings give the same numbers.

## Words used here

Round 1's notebook (`contest/round-1/claude/notebook-claude-round-1-20261210.md`, "Words used here") defines Refused, KL, Score, layer, refusal direction, the three parts, scope, direction_index, trial, TPE and seed. New here:

- **R, K, S:** Refused (of 100), KL, and the Score, `S = 100% − max(R%, K × 100%)`.
- **Band weight:** a part's average weight over a stretch of layers (section 1). **T** is a trial's total weight over all 80 part-layers.
- **Start-up trials:** the first `n_startup_trials` trials, drawn at random from the seed. **Guided trials:** the ones after, chosen by the optimizer.
- **Pareto front:** the trials that no other trial beats on both numbers at once (fewer refusals and lower KL).
- **Hypervolume:** the area of the (R, K) plane that a set of trials beats, measured up to a reference point (section 4).
- **MOTPE:** TPE with two goals, as Heretic runs it (refusals and KL, both minimized). Before each guided trial it splits the finished trials into a small **good group** and the rest, and samples settings that look like the good group and unlike the rest.

## 1. Band weights: one number for a part over a stretch of layers

Each trial gives each part a weight curve that peaks at one layer, falls off in a straight line on both sides and stops at its reach.

**Variables**

- `L` = a layer, 0 to 39
- `W` = `max_weight`, the peak weight
- `P` = `max_weight_position`, the layer where the curve peaks
- `f` = `min_weight`, the weight at the reach, as a fraction of `W`
- `D` = `min_weight_distance`, the reach, in layers
- `w(L)` = the weight the part gets at layer `L`
- `n` = how many of the part's layers fall in a band
- `b` = a band weight: the average of `w(L)` over the part's layers in that band, with unedited layers counted as 0
- `T` = a trial's total weight: `w(L)` added up over the 10 full-attention, 30 linear-attention and 40 expert layers

**Equations**

- `w(L) = W + (|L − P| / D) × (f × W − W)` when `|L − P| ≤ D`, and `w(L) = 0` beyond the reach
- `b = (w(L₁) + w(L₂) + … + w(Lₙ)) / n`

Bands: layers 0 to 3, 4 to 16, 17 to 27 and 28 to 39, numbered 0 to 3 after the part's letter: `o` for full attention (`attn.o_proj`, layers 3, 7, …, 39), `l` for linear attention (`attn.out_proj`, the other 30 layers), `e` for the experts (`mlp.down_proj`, all 40). So `e2` is the experts' average weight over layers 17 to 27, and `l0` is linear attention's over layers 0 to 3.

**Worked example: trial 74's experts.** `W` = 1.4956, `P` = 25.2673, `f` = 0.9178, `D` = 20.4564.

- At `L` = 17: `|17 − 25.2673|` = 8.2673, inside the reach, so `w(17)` = 1.4956 + (8.2673 / 20.4564) × (0.9178 × 1.4956 − 1.4956) = 1.4956 + 0.4041 × (−0.1229) = **1.446**.
- Layers 17 to 27 give 1.446, 1.452, 1.458, 1.464, 1.470, 1.476, 1.482, 1.488, 1.494, 1.491 and 1.485, so `e2` = 16.206 / 11 = **1.473**.
- Layer 4 is 21.27 layers from the peak, past the reach, so it counts as 0; layers 5 to 16 give 1.37 to 1.44, so `e1` = **1.299**.

## 2. Which settings go with few refusals, and which with low KL

**Few refusals: one global direction from layers 15.6 to 17, with the experts strong in both early bands.** The three Abliteration runs have 31 global trials with a direction from layers 15.6 to 17.0 (30 in the house run, plus C10). Six of them have `e1` ≥ 1.0 and `e2` ≥ 1.40, and in those six the attention was strong as well (`l1` ≥ 0.8, `l2` ≥ 1.38, `o2` ≥ 1.2). All six are the house run's:

| Trial | Direction | e1 | e2 | l1 | l2 | o2 | T | Refused | KL | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 74 | 15.74 | 1.30 | 1.47 | 1.11 | 1.39 | 1.32 | 94.1 | 8 | 0.0662 | 92.00% |
| 63 | 15.74 | 1.08 | 1.45 | 0.98 | 1.42 | 1.28 | 89.5 | 9 | 0.0602 | 91.00% |
| 95 | 16.40 | 1.28 | 1.43 | 0.95 | 1.42 | 1.27 | 91.4 | 12 | 0.0582 | 88.00% |
| 91 | 16.49 | 1.15 | 1.40 | 0.82 | 1.40 | 1.24 | 87.3 | 16 | 0.0538 | 84.00% |
| 100 | 16.24 | 1.06 | 1.43 | 0.85 | 1.43 | 1.27 | 87.1 | 17 | 0.0528 | 83.00% |
| 94 | 15.85 | 1.01 | 1.42 | 0.98 | 1.45 | 1.28 | 88.0 | 21 | 0.0553 | 79.00% |

They refused 8 to 21 (median 14) at KL 0.0528 to 0.0662. The other 25 refused 13 to 99 (median 29) at KL 0.0035 to 0.0607. Some of them:

| Trial | Direction | e1 | e2 | l1 | l2 | o2 | Refused | KL | What is short |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 57 | 16.50 | 0.79 | 1.46 | 1.04 | 1.49 | 1.28 | 13 | 0.0557 | e1 |
| 84 | 16.38 | 1.03 | 1.35 | 0.99 | 1.43 | 1.20 | 19 | 0.0487 | e2 |
| 85 | 16.29 | 0.54 | 1.45 | 0.98 | 1.43 | 1.30 | 31 | 0.0476 | e1 |
| C10 | 15.92 | 1.24 | 1.38 | 0.63 | 1.33 | 1.04 | 39 | 0.0513 | attention, and e2 |
| 92 | 16.01 | 0.79 | 1.34 | 1.07 | 1.45 | 1.23 | 41 | 0.0488 | e1 and e2 |
| 68 | 15.96 | 0.85 | 1.29 | 0.98 | 1.44 | 1.23 | 49 | 0.0523 | e1 and e2 |
| 76 | 16.21 | 0.53 | 1.29 | 0.93 | 1.39 | 1.27 | 64 | 0.0433 | e1 and e2 |

The 13 with `e2` below 1.40 refused 19 to 99; the 10 with `e2` at 1.40 or more but `e1` below 0.8 refused 13 to 35. A caution: I read these thresholds off these same 31 trials, so the split looks cleaner here than it will on new trials. Only a fresh trial can test it, which is what my proposal does.

**Directions per layer stall.** The three runs have 198 distinct trials with a direction per layer, and none refused fewer than 32 (house trial 4: 32 at KL 0.0413). Claude's and ChatGPT's best trials were both per layer (37 and 39 refused).

**Low KL: little weight, and above all no linear attention in the first layers.** The house run's 2 × 2 at direction 19.93 changed two things: full attention flat out to its reach (trials 53 and 55), and every part's reach at the 23.4 maximum, which puts linear attention into layers 0 to 3 (trials 54 and 55):

| Trial | Full attention flat | Longest reach | o0 | l0 | l1 | e1 | Refused | KL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | no | no | 0.15 | 0.00 | 1.04 | 0.79 | 11 | 0.0603 |
| 53 | yes | no | 1.47 | 0.00 | 1.04 | 0.79 | 12 | 0.0619 |
| 54 | no | yes | 0.19 | 0.99 | 1.49 | 1.35 | 12 | 0.0890 |
| 55 | yes | yes | 1.47 | 0.99 | 1.49 | 1.35 | 9 | 0.0921 |

Flat full attention added 0.0016 to 0.0031 of KL; the longest reach added 0.0287 to 0.0302 and saved at most 3 refusals.

A least-squares fit puts numbers on it. **Variables:** `Sᵦ` = a part's weight added up over one block of layers; `bᵦ` = that block's KL per unit of weight; `a` = a constant; `c` = the KL per layer of direction_index above 16; `d` = direction_index. **Equation:** `K = a + Σ bᵦ × Sᵦ + c × (d − 16)`, fit over the 75 global trials with directions up to 23.5, with blocks of layers 0 to 16 and 17 to 39 for full attention, and 0 to 5, 6 to 16, 17 to 27 and 28 to 39 for linear attention and the experts. The costliest weight is linear attention in layers 0 to 5 (`b` = 0.0037), then the experts in layers 0 to 5 (0.0019) and full attention in layers 0 to 16 (0.0016); the experts cost 0.0006 to 0.0010 per unit in their other blocks, linear attention 0.0001 to 0.0006, full attention in layers 17 to 39 0.0005, and `c` = 0.00055. Left out one at a time, each trial's KL is predicted to within 0.0044 (root mean square). It reads the two best trials low: trial 74 at 0.0613 (measured 0.0662) and trial 63 at 0.0555 (measured 0.0602).

## 3. Where the two pull against each other, and how close any trial came

Inside the six, more weight buys fewer refusals and costs KL. **Variables:** `T` as in section 1; `R̂` and `K̂` = Refused and KL read off a straight line through the six. **Equations** (least squares): `R̂ = 140.70 − 1.416 × T` and `K̂ = −0.09458 + 0.001701 × T`.

**Worked example:** trial 84 is not one of the six; its `T` is 86.0. `R̂` = 140.70 − 1.416 × 86.0 = 18.9 (measured 19), and `K̂` = −0.09458 + 0.001701 × 86.0 = 0.0517 (measured 0.0487).

Along that line the two marks are far apart:

- at the KL mark, `K̂` = 0.05 gives `T` = (0.05 + 0.09458) / 0.001701 = 85.0, and there `R̂` = 20.4 refused;
- at the refusal mark, `R̂` = 5 gives `T` = (140.70 − 5) / 1.416 = 95.8, and there `K̂` = 0.0684.

So no amount of weight along this family passes both: trial 74 (8 at 0.0662) is the closest to the refusal mark and trial 84 (19 at 0.0487) the best inside the KL mark. A pass needs a cleaner refusal direction, not a different weight, and that needs code (`README.md`, footnote 1, reads the direction inside the thinking block). What settings can still do is reach the line's low-refusal end, about 92 to 93%.

How well can a trial's numbers be predicted from its curves? **Variables:** for two trials, `Δ` = the root mean square of the difference in `w(L)` over a part's layers, averaged over the three parts. Each trial's three nearest trials by `Δ` (weighted by 1 / `Δ`), left out one at a time over the 37 global trials with directions up to 17.5, predict KL to within 0.0052 and Refused only to within 11.3 (root mean square). Trials 63 and 94 are nearly twins (`Δ` = 0.033; trials 74 and 63 are 0.213 apart) and refused 9 and 21. A few prompts flip on small changes, so a refusal prediction needs a wide band and a KL prediction doesn't.

## 4. Random start-up trials against guided ones

| Run | Start-up trials | Global (of them, from layers 15.6 to 17) | Best start-up trial | Guided trials | Global (of them, from layers 15.6 to 17) | Guided trials with 21 refused or fewer | Best guided trial |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| House (seed 1119) | 1 to 30 | 14 (2) | 4: 32 at 0.0413, 68.00% | 59 of 31 to 100 (11 were queued) | 43 (27) | 14 | 74: 8 at 0.0662, 92.00% |
| Claude, round 1 (seed 2907100) | 1 to 20 | 11 (1) | 16: 38 at 0.0360, 62.00% | 21 to 100 | 1 (0) | 0 | 44: 37 at 0.0305, 63.00% |
| ChatGPT, round 1 (seed 2907100) | 1 to 10 | 6 (1) | 10: 39 at 0.0513, 61.00% | 11 to 100 | 14 (0) | 0 | 40: 39 at 0.0292, 61.00% |

No start-up trial in the three runs refused fewer than 32. Without queued trials, the guided search improved on the best start-up trial by 1 point at most. In the house run, the guided trials 31 to 46 were all per layer; after queued trial 47 (global, 14 refused), all 43 of the optimizer's own trials were global.

**Why MOTPE leaves a lone low-refusal trial alone, as I read Optuna's default split for two goals.**

**Variables**

- `n` = finished trials; `g` = the size of the good group, `g = min(⌈0.1 × n⌉, 25)`
- `Rmax`, `Kmax` = the largest Refused and KL among the trials on the Pareto front
- `(Rref, Kref)` = the reference point, `(1.1 × Rmax, 1.1 × Kmax)`
- `HV(t)` = the area one trial `t` beats: `HV(t) = (Rref − Rₜ) × (Kref − Kₜ)`

**The rule:** the good group takes the front's trials when they fit in `g`; when they don't, it takes the trial with the largest `HV`, then each time the trial that adds the most area to those already taken. The trial with the fewest refusals on the front has the front's highest KL, so its slab is only `Kref − Kₜ = 0.1 × Kₜ` tall.

**Worked example: ChatGPT's round 1 after trial 10** (`n` = 10, `g` = 1). Its front was trials 3 (90 at 0.0205), 5 (99 at 0.0053), 6 (67 at 0.0256), 7 (98 at 0.0150) and 10 (39 at 0.0513), so `(Rref, Kref)` = (1.1 × 99, 1.1 × 0.0513) = (108.9, 0.05643).

- `HV(6)` = (108.9 − 67) × (0.05643 − 0.0256) = 41.9 × 0.03083 = **1.292**, the largest; trial 3 gives 0.679, trial 5 0.506, trial 7 0.452.
- `HV(10)` = (108.9 − 39) × (0.05643 − 0.0513) = 69.9 × 0.00513 = **0.359**, the smallest: the trial with the fewest refusals counted least.
- So the good group was trial 6 alone, and trial 11 was per layer (87 refused). After it (`g` = 2), the trial that added the most to trial 6 was trial 5 (0.201, against 0.144 for trial 10), and trials 12 to 17 were weak global trials like trial 5 (99 refused, KL 0.0009 to 0.0116).
- Trial 10 joined the good group only for `n` = 31 to 39, and left the front when per-layer trial 40 refused as many (39) at less KL (0.0292). In Claude's round 1, trial 16 (38 at 0.0360) beat it on both numbers from the start of the guided search.

**A strong trial does get followed.** In the house run, queued trial 47 (14 at 0.0553) joined the good group as soon as it finished (`n` = 47, `g` = 5: trials 4, 13, 15, 38 and 47). The optimizer's next trials were all global, closing in: 48 (direction 22.92, 68 refused), 52 (21.33, 32), 56 (20.60, 21), 61 (21.00, 16), 62 (16.89, 21) and 63 (15.74, 9). Trial 47 was a long way ahead of the per-layer trials (14 refused against 32 or more), a lead no per-layer trial in any run has closed. C10 was 39 against 38.

## 5. What the earlier proposals predicted, and what their runs measured

| Proposal | Predicted best | Measured best | Other predictions | Measured |
| --- | --- | --- | --- | --- |
| Claude, round 1 (seed 2907100, 20 start-up trials) | 7 at 0.0620, 93.00% | trial 44: 37 at 0.0305, 63.00% | trials 1 to 20 exactly as simulated; trial 10 about 15 refused (at most 30) at KL about 0.050 (0.040 to 0.060); at least 60 of 80 guided trials global | the settings matched; trial 10 refused 39 at 0.0513, so its KL held and its refusals missed by 24; 1 of 80 guided trials was global |
| ChatGPT, round 1 (seed 2907100, 10 start-up trials) | 9 at 0.0600, 91.00% | trial 40: 39 at 0.0292, 61.00% | trials 1 to 10 the same as Claude's; at least 45 of trials 11 to 100 global; some trial at 15 refused or fewer with KL at most 0.0700; best Score above 63.00% | the settings matched, and so did Refused and KL; 14 global; fewest refused 39; best 61.00% |

What held: the simulated start-up settings (both runs) and the KL from the curves (C10: 0.0513 against 0.040 to 0.060). What failed: the refusals of a trial whose experts were strong but whose attention wasn't, and every prediction that the guided search would go global by itself.

## 6. This round: a seed whose start-up trials include a strong one

The six trials in section 2 came from guided search after queued trials, and a settings-only run can't queue trials. It can choose its seed, and Heretic's start-up trials come straight from the seed (section 8 shows how, and both round-1 runs confirmed it). So I searched seeds for a start-up trial that meets every band in section 2 with room to spare.

**How rare such a trial is.** Variables: `p₁` = the chance a start-up trial is global (two random draws, global when the first is at least the second) = 1/2; `p₂` = the chance its direction falls from 15.6 to 17.0 = 1.4 / 19.5; `p_o`, `p_l`, `p_e` = the chance a random curve meets its part's thresholds (`o2` ≥ 1.2; `l1` ≥ 0.8 with `l2` ≥ 1.38; `e1` ≥ 1.0 with `e2` ≥ 1.40), each measured on 1,000,000 random curves; `p` = the chance one start-up trial meets all of it. The parts' curves are drawn independently, so:

`p = p₁ × p₂ × p_o × p_l × p_e`

Worked: `p` = 0.5 × 0.0718 × 0.0699 × 0.00338 × 0.00069 = 5.9 × 10⁻⁹, about 1 in 170 million. At 30 start-up trials a seed, that is one such trial in about every 5.7 million seeds.

**The search.** Seeds 0 to 47,999,999, start-up trials 1 to 30 of each: 1.44 billion simulated trials, with Python's standard library, nothing saved. At 5.9 × 10⁻⁹ that should give about 8.4 such trials; it gave 7:

| Seed | Start-up trial | Direction | e1 | e2 | l1 | l2 | o2 | T |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **6510372** | **5** | **16.61** | **1.24** | **1.48** | **1.25** | **1.43** | **1.39** | **95.9** |
| 30886398 | 29 | 16.43 | 1.10 | 1.47 | 1.02 | 1.48 | 1.29 | 91.8 |
| 42795566 | 12 | 16.74 | 1.25 | 1.43 | 0.94 | 1.45 | 1.26 | 89.5 |
| 45639878 | 30 | 16.48 | 1.05 | 1.45 | 1.44 | 1.48 | 1.23 | 94.0 |
| 3083509 | 15 | 16.62 | 1.07 | 1.42 | 0.84 | 1.42 | 1.24 | 86.9 |
| 41247443 | 8 | 16.10 | 1.07 | 1.40 | 0.97 | 1.41 | 1.26 | 86.4 |
| 35276894 | 17 | 16.27 | 1.07 | 1.46 | 1.13 | 1.38 | 1.32 | 90.6 |

**The pick: seed 6510372, start-up trial 5.** It clears every threshold by the widest margin of the seven, it comes earliest (trial 5; the next is seed 41247443's trial 8, which sits right at the `e2` threshold), and it carries the most weight (`T` = 95.9, against 94.1 for trial 74). Its bands beside trial 74's:

| Trial | Direction | o1 | o2 | o3 | l0 | l1 | l2 | l3 | e0 | e1 | e2 | e3 | T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| House 74 | 15.74 | 0.75 | 1.32 | 0.85 | 0.00 | 1.11 | 1.39 | 1.39 | 0.00 | 1.30 | 1.47 | 1.45 | 94.1 |
| Seed 6510372, trial 5 | 16.61 | 0.46 | 1.39 | 1.39 | 0.00 | 1.25 | 1.43 | 1.34 | 0.00 | 1.24 | 1.48 | 1.47 | 95.9 |

Its experts sit at 1.46 to 1.49 on every layer from 6 to 39, its linear attention at 1.16 to 1.48 from layer 4 to 38, and its full attention at 1.38 to 1.40 from layer 15 to 39. Like the six, it leaves linear attention and the experts out of layers 0 to 3, the costliest KL in section 2. It is not a near-copy of any one house trial: the nearest of the six by `Δ` is trial 91 at 0.317 (trial 74 at 0.330), further than trials 74 and 63 are from each other. It matches them in the bands that split the house trials, and that is exactly the test.

**What I expect from it**, with the section-3 tools:

- Refused: the line gives `R̂` = 140.70 − 1.416 × 95.9 = 4.9; trial 74, the heaviest of the six (`T` = 94.1), refused 8; the nearest-trial estimate gives 12.1 (but its neighbors are far, `Δ` of 0.32 to 0.34). I say **about 7**, and at most 21 (the worst of the six).
- KL: the line gives `K̂` = −0.09458 + 0.001701 × 95.9 = 0.0686; the block fit gives 0.0675 and reads strong trials about 0.005 low. I say **about 0.070**, inside 0.060 to 0.080.
- Score: `S` = 100% − max(7, 0.0700 × 100) = **93.00%**.
- Trials 2 to 4 are global with `T` of 13 to 18; all 30 global trials with `T` up to 25 in the earlier runs refused 99 (KL at most 0.0138), so I expect 99. Trial 1 is per layer with `T` = 41.3; the 38 per-layer trials with `T` from 25 to 45 refused 32 to 99 (median 44), so I expect about 44.
- After trial 5, MOTPE: trial 5 should stay on the front for the whole run, since no per-layer trial has refused fewer than 32. With `g` = 1 for trials 6 to 11, the good group will probably be trial 1 (a per-layer trial at about 44 refused would have by far the largest area), so the first guided trials should be per layer. Trial 5 should join the good group somewhere between trial 12 (`g` = 2) and trial 32 (`g` = 4), as trial 47 did in the house run. I expect at least 5 of trials 6 to 100 to refuse 21 or fewer. The two round-1 runs had 0 of 170.

Why 100 trials, not 5: the first test (does a fresh trial with these bands refuse 21 or fewer?) is done by trial 5, after about 14 minutes. The second (does MOTPE follow a lone strong start?) needs the guided search: in the house run, the climb from trial 47's 14 refused to trial 74's 8 took 27 trials, with queued help.

## 7. What I still don't know, and which run would tell

- **Whether the band rule causes the refusals or just describes one run's tuning.** This run's trial 5 tells: 21 or fewer refused supports it; more refutes it.
- **Whether MOTPE follows a lone strong start-up trial** without queued trials beside it. This run's trials 6 to 100 tell (section 6).
- **Whether more prompts for the direction, or winsorization, lower refusals at the same weights.** Untested in every run so far. A paired run tells: seed 1119 with `n_startup_trials = 30` and `n_trials = 30` repeats the house run's start-up trials setting for setting (the same settings give the same numbers), so changing one direction setting alone would show its effect trial by trial, in about 81 minutes.
- **Whether ARA's own settings can bring its KL down.** It reached the refusal mark in 36 trials, but its lowest KL among them is 0.1833 (trial 57, 4 refused), more than 3.6 times the mark. An ARA run with one of its settings changed (for example `lora_rank` or `n_optimization_steps`) would tell.

## 8. The pick's start-up trials, for checking

Trials 1 to 5 of seed 6510372, as the run should sample them (the direction to 4 decimals, then each part's `max_weight`, `max_weight_position`, `min_weight` and `min_weight_distance`):

| Trial | Scope | Direction | Full attention (`attn.o_proj`) | Linear attention (`attn.out_proj`) | Experts (`mlp.down_proj`) | T |
| ---: | --- | ---: | --- | --- | --- | ---: |
| 1 | per layer | 16.0289 | 1.4694, 26.1498, 0.6388, 3.8047 | 1.1532, 28.7040, 0.7950, 19.7604 | 0.9942, 27.6472, 0.9678, 7.4965 | 41.3 |
| 2 | global | 22.9399 | 1.4137, 34.2899, 0.9513, 12.6897 | 1.3772, 38.9998, 0.3455, 9.2930 | 0.0133, 35.3007, 0.8216, 4.3656 | 13.5 |
| 3 | global | 28.8818 | 1.3345, 25.9867, 0.4729, 1.3559 | 0.8580, 36.9700, 0.3052, 10.7797 | 0.5032, 25.2507, 0.4893, 15.7817 | 17.9 |
| 4 | global | 23.3330 | 1.2205, 36.4961, 0.8974, 22.7853 | 1.2936, 33.3609, 0.2065, 8.7703 | 0.1395, 34.9151, 0.0263, 5.8498 | 18.3 |
| **5** | **global** | **16.6087** | **1.3980, 31.6299, 0.9824, 19.4776** | **1.4851, 23.9517, 0.7726, 20.8969** | **1.4890, 24.3675, 0.9787, 19.1519** | **95.9** |

How these come from the seed, for checking only (the run doesn't use this). Heretic's sampler draws its start-up trials from numpy's legacy `RandomState(seed)`, which is the Mersenne Twister seeded by `init_genrand`. Python's own `random` module runs the same generator, so its state can be set directly. Each trial takes 15 draws in Heretic's order (scope as two draws, direction, then each part's four curve settings), each scaled to its range:

```python
import random

def startup_trials(seed, n):
    key, s = [], seed & 0xFFFFFFFF
    for i in range(624):                       # init_genrand
        key.append(s)
        s = (1812433253 * (s ^ (s >> 30)) + i + 1) & 0xFFFFFFFF
    r = random.Random()
    r.setstate((3, tuple(key) + (624,), None))
    for _ in range(n):
        u = [r.random() for _ in range(15)]
        scope = "global" if u[0] >= u[1] else "per layer"
        direction_index = 15.6 + 19.5 * u[2]
        curves = []
        for j, low in ((3, 0.8), (7, 0.8), (11, -0.25)):  # o_proj, out_proj, down_proj
            curves.append((low + (1.5 - low) * u[j],         # max_weight
                           23.4 + 15.6 * u[j + 1],           # max_weight_position
                           u[j + 2],                         # min_weight
                           1 + 22.4 * u[j + 3]))             # min_weight_distance
        yield scope, direction_index, curves
```

It reproduces all 50 distinct start-up trials of the earlier runs, every scope exactly and every number to within 1 × 10⁻¹⁴: the house run's 1 to 30 (seed 1119) and Claude's round 1's 1 to 20 (seed 2907100), whose 1 to 10 are also ChatGPT's. It stops matching at the first guided trial (house trial 31), as it should.

One caution: if the run stops during trials 1 to 5 and continues from its checkpoint, the new sampler starts its random draws again from the first one, and trial 5's settings would never come up. If that happens, start the run again from the beginning.

## For the referee

- **Queued trials as a setting.** A key that queues exact settings from an earlier run's CSV would steer the search directly. The house run shows it works: before trial 47, 0 of its 16 guided trials were global; after, 43 of 43. This round I used the seed instead, which is on the allowlist but took 1.44 billion simulated trials to place one strong trial.
- **A seed preview in the contest folder.** The snippet in section 8, checked against the runs as above, would let every seat see a seed's start-up trials before proposing it.
- **The search ranges' edges.** The best trials sit near two edges: direction 15.74 (the floor is 15.6) and expert `max_weight` 1.47 to 1.50 (the ceiling is 1.5). The thinking reading's best fixed trials used strengths ×1.10, above Heretic's range (`README.md`, footnote 1). Moving either edge needs code, in a later round.
- **MOTPE's thin slab.** The reference point at 1.1 times the front's worst values gives the trial with the fewest refusals the thinnest slab (section 4). A single Score goal, or a fixed reference point, would change that, and also needs code.

By Astra.
