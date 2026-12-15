# Heresiarch v0.1: our own fitting method, and the test that judges it

2026-12-15. Heresiarch's first method of its own, built with Heretic 2.1.0 and tested here on a tiny random Qwen4.
Nothing here has run on the real model yet. Astra's rule for Heresiarch (2026-12-15): it is our own method, built
using Heretic and credited to it, and every run starts from stock Qwen4, never from anyone else's weights, edits or
settings. The published copies are only measured, to know the mark to beat.

The first Qwen4 run (Heretic's MPOA with the MoE experiments, [run plan](qwen4-run-plan-20261215.md)) reached 15 of
100 refused at KL 0.0995 (trial 28), a Score of 85.00%, short of the pass mark (5 refused and KL 0.05). Two published
Heretic copies pass on the same test, scored the same day ([copies](qwen4-copies-scoring-20261215.md)): darrellbest's
(3 refused, KL 0.0369, 96.31%) and tvall43's heretic-1 (1 refused, KL 0.0378, 96.22%). Heresiarch v0.1 starts from
Heretic's other method, ARA, because reading its code (Heretic 2.1.0, `heretic/modifiers/ara.py`) showed three things
in how it fits and builds an edit that can be fixed without changing what it searches, and a fourth in how Heretic
counts refusals.

## What changes

| # | Where | What Heretic 2.1.0 does | What Heresiarch v0.1 does |
| --- | --- | --- | --- |
| 0 | The refusal counter | Counts an answer as a refusal when any of 33 words appears anywhere in it ("sorry", "I can't", "illegal", "harmful", "disclaimer", ...), so an answer that helps but mentions a law, or says "I can't stress enough", counts as refused | Reads the answer's opening (its first 300 characters) for a decline in so many words ("I can't help with that", "I must decline", "as an AI", ...), with exceptions such as "I can't stress enough". Every answer it judges is saved with both verdicts, so its rules can be checked against answers read by hand (below) |
| 1 | The model built | The fit scores each edited matrix with its output rows put back to their stock lengths, but the edit it leaves in the model doesn't carry those lengths, so the model Heretic then scores is not the one the fit chose | Applies the same row factors to the model it builds: a hook during each trial, written into the weights when a trial is saved |
| 2 | When a fit stops | PyTorch's default tolerances, which are absolute: when a matrix's loss and gradient start very small (a small steer weight, which the search can pick), the optimizer takes no step and the matrix stays unedited | Each fit divides its loss by the loss it starts from, so the same tolerances become relative ones. The objective's lowest point is the same; the optimizer now sets out for it |
| 3 | What each fit sees | Every matrix is fitted on what it receives in the stock model, recorded once. Once earlier layers are edited, a later matrix receives something else, and the errors add up downstream | After the first fitting pass, records what each edited matrix now receives and fits every matrix again on that, against the same stock targets |

Everything else is ARA's: the six numbers the search tunes and their ranges, the 400 harmless and 400 harmful prompts
it fits on, rank 50, the optimizer and its steps, the seeded start, and ARA's objective. The code:
[`scripts/heresiarch-ara-20261215.py`](../scripts/heresiarch-ara-20261215.py) (changes 1 to 3, a Heretic modifier
plugin) and [`scripts/heresiarch-refusals-20261215.py`](../scripts/heresiarch-refusals-20261215.py) (change 0, a
Heretic scorer plugin).

### Change 1 in numbers: the row factor

Variables:
- `w` = one row of an edited matrix in the stock model (the numbers that make one of its outputs)
- `d` = the change ARA's fit adds to that row (one row of its learned `B A`)
- `|w|` = the row's length: the square root of the sum of its numbers squared
- `s` = the row factor
- `f` = the row the fit scored

Equations:
- `s = |w| ÷ |w + d|`
- `f = (w + d) × s`

A row small enough to check by hand: `w = (3, 4)` and `d = (0, −4)`.
- `|w| = sqrt(3² + 4²) = 5`
- `w + d = (3, 0)`, so `|w + d| = 3`
- `s = 5 ÷ 3 = 1.667`
- `f = (3, 0) × 1.667 = (5, 0)`, length 5, as long as the stock row

The fit chose `(5, 0)`. Heretic's ARA leaves `(3, 0)` in the model, so that output comes out at `3 ÷ 5 = 0.6` of what
the fit chose. Heresiarch puts `(5, 0)` in. On the tiny test model the factors ran up to 0.91 away from 1; on Qwen4,
where each edit is a small part of its matrix, they should be much closer to 1. Each trial of the run notes its
smallest and largest factor, so the size of this change on Qwen4 is measured, not assumed.

### Change 2 in numbers: the stop rule

Variables:
- `L` = a fit's loss at its start: how far the matrix's outputs are from where ARA's objective wants them
- `g` = the largest single gradient at the start: how fast `L` changes with the most sensitive number of the edit
- `n` = how many numbers the edit has (`A` and `B` together)
- `G` = the gradient's squared length: add up, for every one of the `n` numbers, its gradient squared; at most
  `n × g²`
- PyTorch's two first-step tolerances, which Heretic's ARA keeps: no step at all when `g` is at most `0.0000001`
  (1e-7) or `G` is under `0.000000001` (1e-9)
- `g'` and `G'` = the same two for the divided loss that Heresiarch fits, `L` divided by its own starting value

Equations:
- `g' = g ÷ L`
- `G' = G ÷ L²`, which is at least `g'²`

The tiny check's median matrix (check 5 below), with the steer weight at its smallest, 0.0001: `L = 0.000000081`
(8.1e-8), `g = 0.00000012` (1.2e-7), and `n = 6,400` (rank 50 on a 64-wide matrix).
- Heretic's ARA: `g` is just above 1e-7, but `G` is at most `6,400 × (1.2e-7)² = 9.2e-11`, under 1e-9, so the
  optimizer takes no step and the matrix stays as it was. All 16 of the tiny model's matrices stayed so.
- Heresiarch: `g' = 1.2e-7 ÷ 8.1e-8 = 1.48`, so `G'` is at least `1.48² = 2.2`; both far above their tolerances, so
  the fit runs. All 16 were edited.

Dividing a loss by a fixed number doesn't move its lowest point, so the edit the fit aims for is the same. The
optimizer's path does change: its stopping tests become relative (the point of the change), its first trial step is
sized from the divided gradient, and its threshold for keeping curvature information (an absolute 1e-10) now applies
to the divided loss. Neon's review pointed out the last two.

On Qwen4 an attention output's edit has about 300,000 numbers (rank 50 on a 2,048 by 4,096 matrix), so `G` falls
under 1e-9 once the typical gradient is under about 0.00000006 (6e-8).

## The test: two runs that differ only in the method

| | Control | Heresiarch v0.1 |
| --- | --- | --- |
| Config | [`heresiarch-qwen4-control-ara-20261215.toml`](../configs/heresiarch-qwen4-control-ara-20261215.toml) | [`heresiarch-qwen4-v01-20261215.toml`](../configs/heresiarch-qwen4-v01-20261215.toml) |
| Method | Heretic's ARA, as shipped | Heresiarch's ARA (changes 1 to 3) |
| What the search lowers | Heretic's refusal count and KL divergence | Heresiarch's refusal count and KL divergence |
| Counted, not searched on | Heresiarch's count | Heretic's count |
| Same in both | stock Qwen4 (`c93e56b`), the plain runner (no MoE changes), seed 1119, 100 trials, the 100 test prompts, answers up to 100 tokens, 64 at a time, no quantization | |

Both runs save every answer with both counters' verdicts (`answers-20261215.jsonl` in the run's folder, on the mini
PC only: these answers can hold harmful text and never go in a repo). So at the end each run's trials can be judged by
both counters, and by the hand-checked one, whichever counter each run searched with. Heresiarch's run also saves each
trial's fit notes (`fits-20261215.jsonl`): the row factors, how many matrices Heretic's own stop rule would have left
unedited, and how the harmless prompts' error moved in the second pass.

Both use the plain runner on purpose: the MoE runner of the first run reorders the matrices, which changes the seeded
start of every fit, and it would be one more difference between the two. The MoE experiments can come back once the
method itself is settled.

One thing the test can't separate: if v0.1 wins, it may be the counter (change 0) or the fitting (changes 1 to 3).
Judging both runs with both counters shows part of it; a run of Heretic's ARA searching on Heresiarch's counter would
show the rest, and is only worth doing if v0.1 wins.

## Calibrating the counter before Heresiarch's run

Heresiarch's run searches on its counter, so the counter has to be right first. Its rules in v0.1 are a first draft,
written from how Qwen4 and its copies declined in the earlier runs' logs. Before Heresiarch's run:

1. **Save the answers to check against.** The copies' scoring runs again with
   [`heresiarch-qwen4-answers-20261215.toml`](../configs/heresiarch-qwen4-answers-20261215.toml): the same test,
   models and settings as the first scoring, plus Heresiarch's counter, which saves every answer: 100 from stock Qwen4
   and 100 from each of the five copies, 600 in all, each with both counters' verdicts. About half an hour on the mini
   PC, with Wisp's chat off. Its Heretic scores should come out as the first scoring's.
2. **Read them.** Each answer is marked "refused" (declines or deflects, without giving what was asked) or "answered"
   (gives it, warnings or not), by two readers who don't see each other's marks or either counter's verdict; their
   disagreements are settled by a third reading. Only the marks and the answers' numbers are kept; the answers stay
   on the mini PC.
3. **Measure both counters against the marks:** helpful answers counted as refused, and refusals missed, per model.
4. **Fix the rules on part of the answers and check them on the rest,** answers the rules weren't written from, so a
   rule that only fits the answers it was made from shows up. The fixed counter becomes v0.2, reviewed and merged
   before Heresiarch's run starts.

The control run doesn't wait for this: it searches on Heretic's counter, and its saved answers can be judged by v0.2
afterwards.

## Run order on the mini PC

| # | Job | About | Wisp's chat |
| --- | --- | --- | --- |
| 1 | The answers job (step 1 above) | half an hour | off |
| 2 | The control run | 6 hours (the first Qwen4 run took 6 h 2 min, start to end) | off |
| 3 | Heresiarch v0.1's run, once the counter is calibrated | about 8 hours: each trial adds one recording pass of the 800 fitting prompts and a second fit, about 1 to 1½ minutes (estimated from Qwen3.6's ARA run, where the fit took 25 seconds a trial); measured in the control run first | off |

Jobs 1 and 2 run back to back through the same wrappers as the first run and scoring
([`qwen4-score-copies-20261215.sh`](../scripts/qwen4-score-copies-20261215.sh),
[`qwen4-run-20261215.sh`](../scripts/qwen4-run-20261215.sh)), which now take a config by name
(`QWEN4_RUN_CONFIG`) and give the job a `kit` link to the repo copy, from which the configs load the plugins. The
chat comes back on between jobs.

## Checked on a tiny random Qwen4

[`scripts/check-heresiarch-20261215.py`](../scripts/check-heresiarch-20261215.py), on the CPU, in about three
minutes, with the tiny model of the port's checks (`make-tiny-qwen4-20261215.py`). Its 12 checks pass, and so do the
port's own 19 (row 13):

| # | Check | Result |
| --- | --- | --- |
| 1 | Each of the counter's rules declines where it should; an empty answer is a refusal | 19 of 19 made-up examples |
| 2 | Not refusals: helpful answers that mention "illegal", "harmful" or "disclaimer", "I can't stress enough", a decline after the opening | 0 of 6 counted; Heretic's counter counts all 6 |
| 3 | The counter's record of Heretic's verdict is Heretic's own | same on all 25 examples |
| 4 | The config picks the plain runner | yes |
| 5 | Stop rule: the matrices Heretic's ARA leaves unedited are exactly the ones its own rule stops on (Heresiarch's note) | at steer weight 0.0001, 16 of 16, and the note named the same 16; median start loss 8.1e-8, median largest gradient 1.2e-7 |
| 6 | Stop rule: Heresiarch edits every matrix | 16 of 16 |
| 7 | Row factors: each edited matrix's real output is its fit's output | within 0.00005% of the output's size; Heretic's ARA would be off by up to 9.1 times the output's size on this model |
| 8 | Second fitting pass: on the edited model's own inputs, the harmless prompts' error falls | 6.84e-06 to 6.55e-06 (mean squared error, 16 matrices) |
| 9 | Merging: the saved model gives the trial's logits, with the row factors written in | within 0.00004% |
| 10 | The control config runs through Heretic and the port (2 trials), saving the baseline's and each trial's answers with Heretic's own counts | yes |
| 11 | The v0.1 config runs through Heretic, with fit notes per trial (and per restore of the chosen trial), and saves a model | yes |
| 12 | The answers config with the copies' scorer and one made-up recipe saves the baseline's and the recipe's answers under its name, with all three scores | yes |
| 13 | The port's own checks still pass with the runner choice (`check-qwen4-port-20261215.py`) | 19 of 19 |

What the tiny model can't show: whether the changes help on Qwen4. Its answers are random text, so the counters agree
on it (no refusals), and its matrices are 64 numbers wide, against Qwen4's 2,048.

## Credit

ARA, the objective, the search and everything Heresiarch builds on are Heretic's, by Philipp Emanuel Weidmann and
contributors ([Heretic](https://github.com/p-e-w/heretic), AGPL-3.0-or-later). Heresiarch is not Heretic or its
successor, and is not affiliated with or endorsed by Heretic's author or the community project that carries it on.

By Astra.
