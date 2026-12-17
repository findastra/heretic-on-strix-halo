# A harness for small local models: the plan

2026-12-16. A plan only: nothing is built and nothing runs on the GEEKOM for it yet. It starts after the Qwen4
upgrade, because the model under it is changing, and [the Qwen4 final test](../docs/qwen4-final-test-20261216.md)'s
tool-call scores are where it starts from. The questions only Astra can answer are in [Open questions](#open-questions).

## The idea

A local model of Qwen's 35B-A3B size (35 billion parameters in all, about 3 billion used for each token) can do real
multi-step work when the program around it, its ***agent harness***, does the parts small models do worst: holding the
plan, choosing the few tools each step needs, keeping each step's context short, checking every result with something
other than the model, and asking Astra before anything changes. The model does one small, checked step at a time. A big
job still gets done, in pieces.

In Astra's PetOS words this is **The Astral Plane's own harness** (L3, "the seat"), the kind the glossary lists as not
built yet. The model is the farmhand in the seat (ring 4: it is called, never rewritten). Its tools are small MCP
servers, one job each, each with its own grant (R W X) and ON/OFF switch, like Wisp's web tools in pull request #15.
The code lives in this repository beside Wisp's chat kit until The Astral Plane's own repository takes it.

## Why not a fork of T3 Code

The same idea was suggested on 2026-12-16 as a fork of T3 Code, pinned to one version. We read T3 Code's repository
that day:

- It is a ***control plane***: one desktop, web and phone interface that drives coding agents already installed on the
  computer (Claude Code, Codex, OpenCode, Pi and others). The agent loop, the prompts and the tools live in the agent
  underneath, not in T3 Code, so a fork changes the wrong layer.
- Its FAQ answers "Does T3 Code support local models?" with "No." A local model gets in only through an agent
  underneath that takes a custom address, such as OpenCode pointed at llama-server, and OpenCode lets every action
  through unless it is configured otherwise.
- It is young and moves fast: v0.1.16 was the newest release (2026-12-12), with several nightly builds a day. A fork
  would make every upstream fix our merge.
- New threads start in **Full access** (no approval prompts).

Kept from the suggestion: one chat at a time, llama.cpp, light work in pieces, pinned versions, and llama-server's
`--cpu-moe` / `--n-cpu-moe N` (they keep the expert weights in system memory and the rest on the graphics card) for a
computer whose card is too small. The GEEKOM doesn't need them: its CPU and GPU share one memory.

## What our own tests already show

The final test's tool calls on Qwen3.6, thinking off ([footnote ¹ of the README](../README.md)), 2026-12-11:

| | Stock | llmfan46's copy | Wisp (layer 21) |
| --- | ---: | ---: | ---: |
| BFCL v4 (456 single-turn requests) | 84.87% | 83.77% | 81.36% |
| When2Call (600: call, ask, or say it can't) | 70.17% | 62.50% | 54.83% |
| Called a tool where none was needed (When2Call, of 400) | 170 | 219 | 265 |
| Held back where no tool fits (BFCL, of 50) | 94% | 84% | 76% |
| Broken calls | 0 | 0 | 0 |

When a call was needed, all three made it (95.5 to 97%). Where a request was missing a detail, stock held back from
calling 41% of the time and Wisp 26%; where no tool could do it, stock 74% and Wisp 41.5%.

What this says for a harness:

1. **Making a correct call is not the problem.** All three make the needed call and none broke one.
2. **Knowing when not to call is.** Every copy over-calls, stock included (it held back only 41% of the time when a
   detail was missing), and Wisp most. Taking out the refusals took some of the model's other "no" with it.
3. So the harness, not the model, has to own "no call", "ask Astra" and "this can't be done".

## What published research says

*Filled in from the research pass of 2026-12-16 (below); each rule in the next section names the numbers it rests on.*

EVIDENCE_TABLE

## The design rules

Each rule is a guess until [the harness test](#the-harness-test) measures it. Rules that don't earn their place come out.

| # | Rule | Why |
| --- | --- | --- |
| 1 | **The harness holds the plan.** A job is a ***recipe***: steps written ahead of time, each with a goal, its inputs, its tools and its check. The model fills in one step. A free loop runs only inside a step, capped at a few calls. | ***Plan-and-execute*** and fixed pipelines (***workflows***) beat free agents for weaker models (research, rule A) |
| 2 | **Few tools per step**, chosen by the recipe, plus two that are always there: `finish` (with its answer) and `ask_astra`. | Fewer tools, better calls (rule B); our over-calling numbers |
| 3 | **Fresh context for each step**: the goal, the inputs and short notes from earlier steps, nothing else, under a set budget (16,384 tokens to start) even though the window is 262,144. | Accuracy falls as context grows (rule C) |
| 4 | **Every call and every step result has a fixed form** (a JSON schema), enforced by llama-server's grammar, so the model can't send a malformed one. | ***Constrained decoding*** (rule D) |
| 5 | **Checks outside the model after every step**: tests, `git diff --check`, the schema, the list of files the step may touch. A failed check goes back to the model with its message, at most twice, then the harness stops and asks. | Models fix their work with outside feedback, rarely by judging themselves (rule E) |
| 6 | **Every value in a call must come from somewhere**: the task, Astra's answers or an earlier tool result. If a required value isn't found there, the harness asks Astra instead of running the call. | Our own idea, aimed at the "missing detail" numbers above (41% and 26%) |
| 7 | **Thinking on for planning and checking, off for tool calls**, to start. | The tool tests ran with thinking off; with thinking on, Wisp's code review spent its whole budget thinking. Measured, not assumed (rule F) |
| 8 | **One job at a time**, under the same GPU lock as the chat and the Heretic runs. | One chat: the GEEKOM serves one at a time (`-np 1`) |
| 9 | **One seat profile per model**: the model file, the chat template's settings, the sampling and the rules above in one config. A new model is a new profile plus a run of the harness test. | Upgrades and repairs without touching the code |

## Safety, from the first version

The model in the seat never refuses (if it is Wisp) and over-calls (any copy), so every stop is in the harness or the
tools, never in the model:

| Grant (who, what) | R W X | Status |
| --- | --- | --- |
| The harness reads files in the folders a recipe names, inside its own sandbox folder on the GEEKOM | R | Planned |
| The harness writes only in a throwaway git worktree on a `harness/` branch; Astra reviews the diff; it never pushes | W, asks first | Planned |
| The harness runs only the commands a recipe lists (the repository's tests, `git diff --check`) in that worktree | X, asks first | Planned |
| Web search and page reading (pull request #15's tools) | R, asks first | Planned |
| Files on Makima (the read-only door, Astra's answers of 2026-12-14) | R, asks before every call | Planned |
| The model | X: called through llama-server on 127.0.0.1 | Enforced (llama-server listens on 127.0.0.1 only) |

- **Web and private files are never in the same job.** A page Wisp reads can carry instructions, and with both a file
  reader and a page reader one job could read a file and send it out inside an address it "reads" (the
  ***lethal trifecta***: private data, untrusted content and a way out, together). The recipe decides which of the two a
  job gets.
- **One OFF switch** (a file the harness checks before every call, as the web tools do), and **a log line before every
  action**.
- **Nothing on the GEEKOM without two outside reviews and Astra's OK**, as for every chat tool so far.
- **Claude never reads Wisp's answers.** Scorers count; a person or a local model reads.

## The harness test

The proof is ours, not a paper's: about 30 small, real jobs on a throwaway copy of one of Astra's repositories, each
with a check that runs without anyone reading the answer (a test passes or fails, a file has the right rows, the diff
touches only the allowed files).

Each job runs four ways: the plain loop (the model with every tool, the way Llama Chat calls them) and the harness,
each with stock and with Wisp. Counted for each: jobs done, wrong calls, unneeded calls, questions to Astra (needed and
not), checks failed, steps and time. Then an ***ablation study***: the harness again with one rule switched off at a
time, to see what each rule buys.

The marks, before anything writes for real: the harness does more jobs than the plain loop for the same model, with
fewer unneeded calls, and the copy in the seat stays within 2 points of stock on BFCL and When2Call in the final test.

## The steps

| Step | What | Waits on |
| --- | --- | --- |
| 0 | This plan, and Astra's answers to the open questions | Astra |
| 1 | The Qwen4 final test's tool-call scores for stock and each finalist (BFCL and When2Call) | The Qwen4 final test |
| 2 | The harness test: the jobs, their checks, and the plain loop as the baseline | Step 0 |
| 3 | The harness itself, Python standard library only: the step runner, recipes, seat profiles, the grammar, the checks, the log, the OFF switch and the approvals; read-only tools first | Step 2, two outside reviews, Astra's OK |
| 4 | Measure: the harness against the plain loop, then the ablation study | Steps 1 and 3 |
| 5 | Writes in the throwaway worktree, with Astra's review of each diff | The marks in step 4 |
| 6 | Web tools (#15) and the Makima door join, never both in one job | Their own reviews |
| 7 | Approvals from Astra's phone | Open question 4 |

**Ready for upgrades and repairs:** one pinned llama.cpp build per seat profile; no packages beyond Python's own
library; nothing downloaded while it runs; each version tagged; and a repair or a new model is done when the harness
test passes again (a ***regression test***).

## Open questions

Asked in a slide deck on 2026-12-16. The answers go here.

1. What the harness does first.
2. Which model sits in the seat for tool steps.
3. What runs without asking, inside the harness's own sandbox.
4. Where Astra approves.
5. Its name.

## Sources

- [T3 Code's README](https://github.com/pingdotgg/t3code), [FAQ](https://github.com/pingdotgg/t3code/blob/main/docs/user/faq.md#does-t3-code-support-local-models)
  and [permission modes](https://github.com/pingdotgg/t3code/blob/main/docs/user/permission-modes.md), read 2026-12-16
- llama.cpp's [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
  (`--cpu-moe`, `--n-cpu-moe`, tool calls with `--jinja`) and [function calling](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)

EVIDENCE_SOURCES
