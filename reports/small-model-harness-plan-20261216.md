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

A research pass on 2026-12-16 opened each source below. Several of the 2026 preprints are new and barely cited, and
only one (Wang 2026) tests harnesses on models this small, with one run per cell; its own authors warn against reading
a trend across model sizes from it. So these numbers set the starting rules, and [our own test](#the-harness-test)
decides which stay.

| Question | Finding, as published | Source |
| --- | --- | --- |
| How many tools | With every tool in the prompt, the right one was picked 13.6% of the time; with a retrieved short list, 43.1%, on about half the tokens | RAG-MCP (Gan, 2025) |
| | Offering 3 to 5 retrieved tools out of about 50: up to 70% less time and higher success, with no fine-tuning (Qwen2 1.5B and 7B, Llama 3.1 8B) | Less is More (Paramanayakam, 2024) |
| | With one unneeded tool present, the answer rate fell from 98.2% to 63.5% | When Tools Get in the Way (Paturi, 2026) |
| Who holds the plan | A plan-then-execute harness with completion checks that run code, and with repeated actions blocked, scored best at every size from 0.75B to 4.7B; taking out the repeat-blocking cost 0.411 at 0.75B | Harness Leverage Across Model Size (Wang, 2026) |
| | Planning once instead of deciding step by step (ReAct): 70.0 → 77.8% and 59.6 → 68.1%; ReAct repeated a call in about 20% of one task set | LLMCompiler (Kim, 2023) |
| | A fixed find → fix → check pipeline beat the open agents of its day on SWE-bench Lite (32.0%, $0.70 a fix) | Agentless (Xia, 2024) |
| | Several agents instead of one: 1.4 to 4.7 times the tokens and 2.6 to 5.8 times the time, with no significant gain overall | Agent architecture trade-offs (Nandi, 2026) |
| Short context | The same facts spread over many turns: 39% worse; all in one fresh prompt: 95% of the full score | Lost in multi-turn conversation (Laban, 2025) |
| | Length alone hurt, even when the model found every fact it needed: drops of 13.9% to 85% | Context length alone hurts (Du, 2025) |
| | A 100-line view of a file beat the whole file (18.0 vs 12.7), the last 5 results beat the whole history (18.0 vs 15.0), and a linter check on each edit beat none (18.0 vs 15.0) | SWE-agent (Yang, 2024) |
| Fixed forms | Thinking freely, then a fixed form only for the answer: 31%, against 22% with everything constrained (Qwen2.5 1.5B) | CRANE (Banerjee, 2025) |
| | Constrained output matched or beat free output (Llama 3.1 8B, GSM8K 80.1 → 82.4 in llama.cpp), at about twice the time per token | JSONSchemaBench (Geng, 2025) |
| Checking | Self-review with nothing from outside made answers worse (Llama 2 on GSM8K, 62.0 → 36.5) | Huang, 2023 |
| | A small model's own checker added 0.3 to 0.4 points; a strong outside checker 4.2 to 6.2; a perfect one 8.8 to 11.1 | Zhang, 2024 |
| | Retrying with unit-test results helped (47.2 → 53.2); retrying without running anything hurt (61.4 → 57.6) | Self-Debug (Chen, 2023) |
| Not calling | Called a tool where it should have asked or said it can't: Qwen2.5 3B 23% of the time, Llama 3.1 8B 67% | When2Call (Ross, 2025) |
| | Over 30% of tool use was unneeded; fewer calls raised accuracy (51.0 → 54.8%) | SMART (Qian, 2025) |
| Thinking | Qwen3-30B-A3B on BFCL v3: 69.1 with thinking, 58.6 without | Qwen3 technical report (2025) |
| | Thinking raised false calls when unneeded tools were offered (Qwen3 8B, 36.2 → 56.8%) | The Reasoning Trap (Yin, 2025) |
| Examples | A few worked examples: +21.5%; tool documentation: +5.0% (Llama 3.2 3B) | Meta-Tool (Kumar, 2026) |

Two engineering notes, not measurements: Qwen3.6's model card has thinking on by default and recommends keeping earlier
thinking for agent work, and llama.cpp's function-calling docs warn that a heavily compressed memory cache (`-ctk q4_0`)
can badly hurt tool calls.

**What the evidence doesn't settle:** whether splitting one model into roles by prompts alone helps (the gains came
from a separate fine-tuned model per role); thinking on or off for tool calls on a 35B-A3B model (no outside data for
Qwen3.6 or Qwen4); the best number of tools at 3 billion active parameters; whether fixed forms hurt reasoning (still
argued); and anything about abliterated models: no source tests one. That last gap is ours to fill.

## The design rules

Each rule is a guess until [the harness test](#the-harness-test) measures it. Rules that don't earn their place come out.

| # | Rule | Why |
| --- | --- | --- |
| 1 | **The harness holds the plan.** A job is a ***recipe***: steps written ahead of time, each with a goal, its inputs, its tools and its check. The model fills in one step at a time. A free loop runs only inside a step, capped at a few calls, and the same action twice in a row is blocked. | ***Plan-and-execute*** and fixed pipelines (***workflows***) beat free agents for weaker models: Wang (repeat-blocking alone worth 0.411 at 0.75B), LLMCompiler, Agentless |
| 2 | **Only the tools a step needs**, never more than about 10, plus three that are always there: `finish` (with its answer), `ask_astra` and `cannot`. A step that needs no tool gets none. | RAG-MCP, Less is More, Paturi (98.2 → 63.5%), When2Call, SMART; our over-calling numbers |
| 3 | **Fresh, short context for each step**: the goal, the inputs, short notes from earlier steps and the last few tool results, with file views capped (100 lines), under a budget (16,384 tokens to start) even though the window is 262,144. | Laban (95% vs 39% worse), Du, SWE-agent |
| 4 | **Think freely, then a fixed form for the call or the answer only** (a JSON schema, enforced by llama-server's grammar), so a call can't be malformed and the thinking isn't squeezed. | ***Constrained decoding***: CRANE (31 vs 22), JSONSchemaBench |
| 5 | **Checks outside the model after every step**: tests, a linter, `git diff --check`, the schema, the list of files the step may touch. Only a failed outside check sends the model back, with the error text, at most twice; then the harness stops and asks. No "check your own work" loops. | Huang, Zhang (own checker +0.3, strong checker +6.2), Self-Debug, SWE-agent's linter |
| 6 | **Every value in a call must come from somewhere**: the task, Astra's answers or an earlier tool result. If a required value isn't found there, the harness asks Astra instead of running the call. | Our own idea, aimed at the "missing detail" numbers above (41% and 26%) |
| 7 | **Clear tool descriptions and a few worked examples for each kind of step**, picked by the recipe. | Meta-Tool (+21.5% from examples) |
| 8 | **Thinking set per kind of step, and measured**: on for planning and checking; on and off both tried for steps that only make a call. | The Qwen3 report (69.1 with, 58.6 without) against The Reasoning Trap (more false calls with thinking); with thinking on, Wisp's code review on 2026-12-13 spent its whole budget thinking |
| 9 | **One model in the seat, not a team of agents**, to start. | Nandi (a team costs 1.4 to 4.7 times the tokens, no clear gain); the role-split gains came from fine-tuned models |
| 10 | **One job at a time**, under the same GPU lock as the chat and the Heretic runs. | The GEEKOM serves one chat at a time (`-np 1`) |
| 11 | **One seat profile per model**: the model file, the chat template's settings, the sampling, thinking per kind of step, and a memory cache kept uncompressed or at most 8-bit. A new model is a new profile plus a run of the harness test. | Upgrades and repairs without touching the code; llama.cpp's warning on `-ctk q4_0` |

## Safety, from the first version

The model in the seat never refuses (if it is Wisp) and over-calls (any copy), so every stop is in the harness or the
tools, never in the model:

| Grant (who, what) | R W X | Status |
| --- | --- | --- |
| The harness reads files in the folders a recipe names, inside its own sandbox folder on the GEEKOM | R | Planned |
| The harness writes only in a throwaway git worktree on a `harness/` branch; Astra reviews the diff; it never pushes | W, asks first | Planned |
| The harness runs only the commands a recipe lists (the repository's tests, `git diff --check`) in that worktree | X, asks first | Planned |
| Web search and page reading (pull request #15's tools) | R, asks first | Planned |
| Files on Astra's desktop PC (the read-only door, her answers of 2026-12-14) | R, asks before every call | Planned |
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
| 6 | Web tools (#15) and the desktop PC's read-only door join, never both in one job | Their own reviews |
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

- Tools: [RAG-MCP](https://arxiv.org/abs/2505.03275), [Less is More](https://arxiv.org/abs/2411.15399),
  [When Tools Get in the Way](https://arxiv.org/abs/2609.14157)
- The plan: [Harness Leverage Across Model Size](https://arxiv.org/abs/2611.21407), [LLMCompiler](https://arxiv.org/abs/2312.04511),
  [Agentless](https://arxiv.org/abs/2407.01489), [Agent architecture trade-offs](https://arxiv.org/abs/2611.12953)
- Context: [Lost in multi-turn conversation](https://arxiv.org/abs/2505.06120), [Context length alone hurts](https://arxiv.org/abs/2510.05381),
  [SWE-agent](https://arxiv.org/abs/2405.15793)
- Fixed forms: [CRANE](https://arxiv.org/abs/2502.09061), [JSONSchemaBench](https://arxiv.org/abs/2501.10868)
- Checking: [Huang 2023](https://arxiv.org/abs/2310.01798), [Zhang 2024](https://arxiv.org/abs/2404.17140),
  [Self-Debug](https://arxiv.org/abs/2304.05128)
- Not calling: [When2Call](https://arxiv.org/abs/2504.18851), [SMART](https://arxiv.org/abs/2502.11435)
- Thinking and examples: [Qwen3 technical report](https://arxiv.org/abs/2505.09388), [The Reasoning Trap](https://arxiv.org/abs/2510.22977),
  [Meta-Tool](https://arxiv.org/abs/2604.20148)
