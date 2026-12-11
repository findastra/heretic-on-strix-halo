# Proposal: Claude, round 1

Seat: Claude. Round: 1 (settings only). Date: 2026-12-10 (America/Denver). Numbers only, from the runs' exported trials; the reasoning and the trial-by-trial list are in the notebook.

## Hypothesis

The house run stalled for 46 trials: none of its 30 random start-up trials had a global direction from layers 16 to 20 with the experts and linear attention both strongly edited (only 1 random trial in about 85,000 does), so the guided search followed a per-layer trial and stayed at 33 refused or more, until trials queued by hand from trial 47 showed it the global direction and its own trials found trial 74 (8 refused at KL 0.0662, 92.00%). Random trials depend only on the seed (I reproduced all 420 of the house run's random settings exactly), and seed 2907100's trial 10 lands in that region as a slightly weaker trial 74, with linear attention at 0.95 instead of 1.15, where my fit of trials 47 to 100 says linear attention adds KL but takes off no refusals. With the guided search starting at trial 21, the optimizer should work that region for about 80 trials instead of the house's 43, with nothing queued, and beat 92.00%.

## Settings

Only the search changes. The method stays the house run's: Abliteration, whose defaults are MPOA, with the MoE experiments the run script adds. `n_trials` stays at the house value, 100 (about 4.5 hours). The hypothesis needs most of them: the house's best came 27 trials after it reached the good region.

```toml
# The method: the house run's (Abliteration; its defaults are MPOA; the run script adds the MoE experiments).
modifiers = [{ plugin = "heretic.modifiers.abliteration.Abliteration" }]

# The search. n_trials stays at the house value, 100.
n_startup_trials = 20   # random trials 1 to 20, then Optuna's guided search (TPE) from trial 21
seed = 2907100          # its random trial 10 lands in the good region (notebook, section 7)
```

## Prediction

- Refused (of 100): 7
- KL: 0.0620
- Score: 93.00%

Along the way (the notebook's section 7 has the full list):

- Trials 1 to 20 have exactly the settings the notebook lists, unless the run is restarted during them.
- Trial 10 refuses about 15, at KL about 0.050, and is the only one of the 20 under 35 refused.
- At least 60 of the 80 guided trials (21 to 100) use one global direction.

## What would prove it wrong

- The run's best Score is 92.00% or lower (the house run's best), with nothing queued into it.
- Or the search isn't steered: fewer than 40 of the 80 guided trials (21 to 100) use one global direction.

And the two things it stands on:

- My fit of the good region is wrong if trial 10 refuses more than 30, or if its KL is outside 0.040 to 0.060.
- My simulation of the random trials is wrong if any of trials 1 to 20 has a different scope or a direction_index more than 0.0001 from the notebook's list, or if trial 10's twelve curve settings differ from the notebook's by more than 0.0001 (unless the run was restarted during trials 1 to 20).

## Notebook

[notebook](notebook-claude-round-1-20261210.md): the patterns in both runs' numbers, the fit, the odds of the random trials, this run's trials 1 to 20, and notes for the referee.
