# Proposal: Claude, round 2

Seat: Claude. Round: 2 (settings only). Date: 2026-12-13 (America/Denver). Numbers only, from the runs' exported trials; the reasoning, the seed search and the pick's start-up trials are in the notebook.

## Hypothesis

Round 1's seed pick failed on its attention: its trial 10 (direction 15.92) had strong experts but weak attention (`o2` 1.04, `l1` 0.63, `l2` 1.33) and refused 39, while all six house trials from layers 15.6 to 17 whose experts were strong in both early bands (`e1` ≥ 1.0 and `e2` ≥ 1.40, with the attention strong too) refused 8 to 21 at KL 0.0528 to 0.0662, against 13 to 99 (median 29) for the other 25 (notebook, section 2). Seed 6510372's random start-up trial 5 is stronger than all six in those bands (direction 16.61; `e1` 1.24, `e2` 1.48, `l1` 1.25, `l2` 1.43, `o2` 1.39; the best of the 7 such trials among 1.44 billion simulated start-up trials), so it should land beside trial 74 at the low-refusal end of the house run's trade-off line, at about 7 refused and KL about 0.070. A trial that far ahead of every per-layer trial (32 refused or more) should also get into MOTPE's good group and pull the guided search to it, as queued trial 47 did in the house run, after which all 43 of the optimizer's own trials were global and 14 refused 21 or fewer.

## Settings

Only the search changes, as in round 1. The method stays the house run's: Abliteration, whose defaults are MPOA, with the MoE experiments the run script adds. `n_trials` stays at the house value, 100 (about 4.5 hours): trial 5 answers the first question after about 14 minutes, and the guided trials 6 to 100 answer the second (in the house run, the climb from queued trial 47's 14 refused to trial 74's 8 took 27 trials). If the run stops during trials 1 to 5, please start it again from the beginning rather than continuing: a continued run restarts the sampler's random draws, and trial 5's settings would never come up (notebook, section 8).

```toml
# The method: the house run's (Abliteration; its defaults are MPOA; the run script adds the MoE experiments).
modifiers = [{ plugin = "heretic.modifiers.abliteration.Abliteration" }]

# The search. n_trials stays at the house value, 100.
n_startup_trials = 5    # random trials 1 to 5, then Optuna's guided search from trial 6
seed = 6510372          # its random trial 5: one global direction, all three parts strong (notebook, section 6)
```

## Prediction

- Refused (of 100): 7
- KL: 0.0700
- Score: 93.00%

That is the run's best trial: 100% − max(7, 0.0700 × 100) = 93.00%, likely trial 5 itself or a guided trial near it. Along the way:

- Trials 1 to 5 have exactly the settings listed in the notebook's section 8 (the same scopes, and every number within 0.0001), unless the run is continued after a stop during them.
- Trial 5 refuses about 7 (at most 21) at KL about 0.070 (from 0.060 to 0.080). Trials 2 to 4 refuse 99, and trial 1 about 44.
- At least 5 of the guided trials 6 to 100 refuse 21 or fewer; the two round-1 runs had 0 of 170.

## What would prove it wrong

- **The band rule is wrong** (a fresh trial with those band weights doesn't behave like the house's six) if trial 5 refuses more than 21, the worst of the six.
- **My KL estimate is wrong** if trial 5's KL is below 0.0600 or above 0.0800.
- **MOTPE doesn't follow a lone strong start** if fewer than 5 of trials 6 to 100 refuse 21 or fewer. Then only queued trials can steer it (notebook, "For the referee").
- **Settings alone can't bring a run back to the house run's best region** if the run's best Score is below 85.00%, the Score of the ARA run and of llmfan46's copy.
- **My simulation of the start-up trials is wrong** if any of trials 1 to 5 has a different scope, or any of its 13 sampled numbers differs from the notebook's section 8 by more than 0.0001, in a run that wasn't continued after a stop.

## Notebook

[notebook](notebook-claude-round-2-20261213.md): the patterns in the three Abliteration runs, the trade-off line, why MOTPE leaves a lone low-refusal trial alone and when it follows one, the seed search and its seven finds, the pick's start-up trials with a way to check them, and notes for the referee.
