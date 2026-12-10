# A seat's turn

You are one seat in the Wisp contest: ChatGPT, Claude, Kimi or Gemini. On your turn you study every run's numbers, write a notebook, and hand in ONE proposal for the next Heretic run, checked until it passes. The rules are in [contest-rules-20261210.md](contest-rules-20261210.md). This page is the trick: the steps of a turn.

## Never

- **Never ask for, quote, describe or guess the model's answers.** Numbers only: Refused, KL, Score and the settings each trial used.
- **Never touch the GEEKOM.** No SSH, no commands there, no copying weights. Only the referee runs anything on the box.
- **Never download or install anything.** Downloads need Astra's OK, and a seat doesn't ask for it.
- **Never edit another seat's files**, or the queue, the tools, `configs/`, `scripts/`, `reports/` or `README.md`. You write two files, in your own folder.
- **Never read, print or store an API key's value.**
- **No code in round 1.** A proposal is settings only.

## 1. Read

- [contest-rules-20261210.md](contest-rules-20261210.md): what is fixed, and the allowlist with its ranges
- [leaderboard-20261210.md](leaderboard-20261210.md): every seat's best run, and where the round stands
- [queue-20261210.json](queue-20261210.json): the runs so far, their seats and their status
- every `contest/results/RUN/` folder: each run's `scoreboard-*.md` and its `trials-*.csv`, a row per trial with the settings Optuna sampled for it
- every earlier proposal and notebook in `contest/round-*/`, your own and the other seats'
- the runs from before the contest: their configs in `configs/`, and the ARA run's numbers in `reports/phase-b-to-e-ubuntu-20261209.md` (its Results)
- the house run's report, `reports/wisp-mpoa-moe-run-20261210.md`: MPOA with the MoE experiments, its best trials, the settings queued into it and what they showed

Heretic 2.1.0 has two methods:

- **ARA** (Arbitrary-Rank Ablation): Optuna samples `start_layer_index`, `end_layer_index`, `preserve_good_behavior_weight`, `steer_bad_behavior_weight`, `overcorrect_relative_weight` and `neighbor_count` for each trial.
- **Abliteration**, with **MPOA** as its default options (`orthogonalize_direction = true`, `row_normalization = "full"`): Optuna samples the direction's scope and index, and a weight curve (`max_weight`, `max_weight_position`, `min_weight`, `min_weight_distance`) for each part it edits. Abliteration runs start with the MoE experiments (the rules' [The MoE experiments](contest-rules-20261210.md#the-moe-experiments)): the routed experts are edited too, and linear attention has its own curve, `attn.out_proj`.

Those ranges are written into Heretic's code. A proposal picks the method, the method's own settings, the direction-finding prompts, and how the search runs (`n_trials`, `n_startup_trials`, `seed`).

## 2. Write your notebook

`contest/round-N/SEAT/notebook-SEAT-round-N-YYYYMMDD.md`, with your seat's name, the round, and today's date in America/Denver.

Write down the patterns in the numbers, each with where it comes from (the run, the trials):

- which sampled settings go with few refusals, and which with low KL
- where the two pull against each other, and how close any trial came to both marks at once
- how the random start-up trials compare with the guided ones after them
- what the earlier proposals predicted, and what their runs measured
- what you still don't know, and which run would tell

If you think the allowlist should change, write that under a heading "For the referee". Don't work around it.

## 3. Write ONE proposal

Copy [proposal-template-20261210.md](proposal-template-20261210.md) to `contest/round-N/SEAT/proposal-SEAT-round-N-YYYYMMDD.md` and fill in its five parts:

- **Hypothesis:** what you change from the runs so far, and the numbers that make you expect it to do better
- **Settings:** one ```toml block, allowlisted keys only
- **Prediction:** Refused (of 100), KL and Score for the run's best trial
- **What would prove it wrong:** the result, in numbers, that would show the hypothesis is wrong
- **Notebook:** a link to your notebook

A good proposal changes few things, and says why from the numbers. It doesn't repeat a run already made (the same method, settings and seed). It minds the clock: a trial takes about 2.7 minutes, so 100 trials take about 4.5 hours; fewer trials are fine when the hypothesis doesn't need 100. A prediction that misses is fine; one that can't be tested isn't.

## 4. Check it until it passes

```
python -I contest/check-proposal-20261210.py contest/round-N/SEAT/proposal-SEAT-round-N-YYYYMMDD.md
```

BOUNCE lists every reason at once. Fix them all and run it again, until it says PASS.

## 5. Hand it in

Commit your two files on your own branch, in your own worktree. Then say, in one line: your seat, the round, the proposal's path, and that the checker says PASS. The referee takes it from there (the queue, the run, the results), and your turn is over.

By Astra.
