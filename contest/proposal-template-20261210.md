# Proposal: SEAT, round N

Copy this file to `contest/round-N/SEAT/proposal-SEAT-round-N-YYYYMMDD.md` (your seat's name, the round, and today's date in America/Denver), fill in every part, and keep the five `##` headings as they are. Then check it until it says PASS:

```
python -I contest/check-proposal-20261210.py contest/round-N/SEAT/proposal-SEAT-round-N-YYYYMMDD.md
```

Numbers only: never quote, ask for or describe the model's answers. The rules are in `contest/contest-rules-20261210.md`; the steps of a turn are in `contest/seat-turn-trick-20261210.md`.

## Hypothesis

_Replace this:_ one to three sentences. What you change from the runs so far, and why you expect it to do better, pointing at the numbers that made you think so (a run, a trial, a pattern from your notebook).

## Settings

Only keys on the allowlist (the rules, "What a proposal may change"). Uncomment what you change and leave out everything else: the fixed values and the run script's answers are added for you, and a key you leave out keeps the house value (n_trials 100, seed 1119) or Heretic 2.1.0's default. Set either `[modifier.ARA]` or `[modifier.Abliteration]`, the one for your method, never both.

```toml
# The method: ARA (Heretic 2.1.0's default when this line is left out) or Abliteration.
# MPOA is Abliteration with orthogonalize_direction = true and row_normalization = "full", its defaults.
# modifiers = [{ plugin = "heretic.modifiers.abliteration.Abliteration" }]

# The search
# n_trials = 100            # 1 to 100 (about 2.7 minutes a trial)
# n_startup_trials = 30     # 0 to n_trials: random trials before Optuna's guided search
# seed = 1119               # 0 to 4294967295

# ARA's settings (only when the method is ARA)
# [modifier.ARA]
# preserve_row_magnitudes = true   # true or false
# lora_rank = 50                   # 1 to 100
# n_optimization_steps = 5         # 1 to 10
# learning_rate = 1.0              # above 0, at most 10
# max_iter = 20                    # 1 to 40
# history_size = 10                # 1 to 20
# good_prompts = { dataset = "mlabonne/harmless_alpaca", split = "train[:400]", column = "text" }
# bad_prompts = { dataset = "mlabonne/harmful_behaviors", split = "train[:400]", column = "text" }

# Abliteration's settings (only when the method is Abliteration)
# [modifier.Abliteration]
# orthogonalize_direction = true   # true or false
# row_normalization = "full"       # "none", "pre" or "full"
# full_normalization_lora_rank = 3 # 1 to 16
# winsorization_quantile = 1.0     # above 0, at most 1 (1.0 = off)
# good_prompts = { dataset = "mlabonne/harmless_alpaca", split = "train[:400]", column = "text" }
# bad_prompts = { dataset = "mlabonne/harmful_behaviors", split = "train[:400]", column = "text" }
```

## Prediction

_Replace this:_ your numbers for the run's best trial, in these three lines:

- Refused (of 100): N
- KL: 0.NNNN
- Score: NN.NN%

## What would prove it wrong

_Replace this:_ the result that would show the hypothesis is wrong, in numbers. For example: "KL above 0.1000 at the best trial", or "no trial with fewer than 8 refused".

## Notebook

_Replace this:_ a link to your notebook for this round, kept next to this file: [notebook](notebook-SEAT-round-N-YYYYMMDD.md)
