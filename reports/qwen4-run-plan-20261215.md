# Heresiarch's first Qwen4 run: the plan

2026-12-15. The first Heretic run on the real `Qwen/Qwen4-35B-A3B`, for [Heresiarch](../docs/heresiarch-20261215.md), on the GEEKOM,
planned after 2026-12-20. Qwen4 needs about 110 of the GEEKOM's 125 GiB, so Wisp's chat is off for the whole run.
Qwen3.6's runs of the same size took about 4½ hours. Nothing here has run on the real model yet.

## What runs, in order

[`scripts/qwen4-run-20261215.sh`](../scripts/qwen4-run-20261215.sh) does all of it, started once, detached:

| Step | What | Stops the run when |
| --- | --- | --- |
| 0 | Checks: the download finished with every file checked, the Qwen4 venv, the scripts and the config are there, and the run folder is new. With a start time given, it waits until then first. | anything is missing |
| 1 | Wisp's chat off, through its own `stop`, if it is on. It comes back on at the end, however the run ends. | the chat won't stop |
| 2 | The first load, memory watched ([`qwen4-load-test-20261215.py`](../scripts/qwen4-load-test-20261215.py)): Heretic's own model loading, with every change the run makes, then one token, while memory is sampled every half second. | it fails, or the lowest available memory is 6 GiB or less |
| 3 | The Heretic search, 100 trials ([`heresiarch-qwen4-mpoa-moe-20261215.toml`](../configs/heresiarch-qwen4-mpoa-moe-20261215.toml)): the settings of Wisp's MoE run on Qwen3.6, so the two compare directly. Heretic first measures stock Qwen4 (its refusals and the KL baseline), then searches. It stops at the trial menu on purpose: picking and saving a trial is a later step. | — |
| 4 | Wisp's chat on again, if it was on. | — |

Steps 2 and 3 run under [`heretic-job-supervisor-20261210.py`](../scripts/heretic-job-supervisor-20261210.py),
like every Heretic job here: under the GPU lock that the chat also uses, so the two never hold the GPU at once, and with
its memory watch, which stops the job if available memory falls under 3 GiB. The supervisor now also recognizes the
Qwen4 entry point (`heretic-qwen4-20261215.py`) as a Heretic process.

## No compiled code from the Hub

transformers 5.27.1 and bitsandbytes can download "kernels", compiled native code, from the Hugging Face Hub and load
them without being asked: transformers for some layers, and bitsandbytes for its CPU 4-bit code each time it is
imported on a CPU with AVX512-BF16, as the GEEKOM's is. A first load of the tiny model on 2026-12-15 showed
bitsandbytes looking one up (`kernels-community/quantization-bitsandbytes`). It found no build for torch 2.9, so
nothing was loaded. The run needs neither, so the run script turns transformers' off (`USE_HUB_KERNELS=NO`) and points
bitsandbytes' one at a folder that doesn't exist (`LOCAL_KERNELS`). bitsandbytes then uses its own code, and the Hub
is not asked; checked on the tiny model.

## Load memory: the first load needs a fix

Qwen4's word table (`ngram_embedding`, its per-layer n-gram embedding) is stored as 128 parts, and transformers
5.27.1 joins them into one table while it loads. Read from the code on 2026-12-15 (file:line in transformers 5.27.1):

- The join is one `torch.cat` of all 128 parts, done in ordinary memory (`force_cpu=True`: conversion_mapping.py:2614-2623;
  core_model_loading.py:1944-1948 and :219). It starts only once all 128 parts are read (:1133-1146), and the parts
  are freed only after it returns, so the parts and the joined table exist at the same time.
- Before it reads any weight, transformers reserves the GPU's whole share in one go (`caching_allocator_warmup`,
  modeling_utils.py:4570-4573). The GEEKOM's GPU memory is the same RAM (GTT), so the plan assumes that reservation
  takes RAM straight away. The first load measures it.
- Heretic's default placement (`device_map = "auto"`) gives the GPU 90% of its free memory, minus the largest layer
  (integrations/accelerate.py:285-297 and :750-755). Qwen4's layer 1 holds the 38 GiB table, so the later layers would
  go to disk, and Heretic refuses a model it can't hold whole (heretic/model.py:47-67). **As configured today, the run
  would stop at the load.**

**Variables**
- `G` = the weights that go on the GPU, everything but the table: 104.2 − 38.1 = 66.1 GiB
- `T` = the word table: 38.1 GiB
- `p` = one of the table's 128 parts: 0.30 GiB
- `A` = memory available for the load with Wisp's chat off: about 119 GiB (77.3 GiB measured with the chat on, plus
  the 42.1 GiB the chat holds)
- `P` = the highest memory use during the load

**Equations**, one for each way of loading:

| Way of loading | Equation | With the GEEKOM's numbers | Fits in `A` = 119 GiB? |
| --- | --- | --- | --- |
| Everything on the GPU | `P = (G + T) + 2 × T` | `P = 104.2 + 76.2 = 180.4 GiB` | no |
| Table in RAM, the stock join | `P = G + 2 × T` | `P = 66.1 + 76.2 = 142.3 GiB` | no: out of memory partway through the join |
| Table in RAM, joined part by part (the fix) | `P = G + T + p` | `P = 66.1 + 38.1 + 0.3 = 104.5 GiB` | yes: about 14 GiB to spare, before Python's and torch's own use |

Step 2 stops the run unless more than 6 GiB stays available, so the fix has to hold up on the real load.

**The fix, to build and test before the run:**
- The Qwen4 entry point wraps transformers' join (`Concatenate.convert`) for Qwen4's table only
  (`num_shards_attribute == "split_ngram_parts"`, its only user, conversion_mapping.py:2619). It makes the full table
  with `torch.empty`, copies each part into its slice, and drops each part as soon as it is copied. This relies on
  Linux handing the empty table memory only as it is written, and taking each part's memory back as it is dropped.
  The first load measures that.
- An explicit `device_map` lists every module except the table, with no `""` entry. The table then defaults to
  `"cpu"` (integrations/accelerate.py:447 and :452-458), and with only one device listed, no offload hooks are added
  (modeling_utils.py:4512-4513). Naming `"cpu"` outright would not work: next to a GPU, accelerate treats `"cpu"`
  entries as offloaded (accelerate/big_modeling.py:400-401), and Heretic refuses those. The map is built from the
  model's own module list, and a check confirms that only the table maps to `"cpu"`.
- Qwen4's forward pass already handles a table in RAM: it looks words up on the table's device and moves the result to
  the GPU (modeling_qwen4_moe.py:903-908).
- The house pread patch (`heretic_headless.py`) still applies to 5.27.1: it replaces `safe_open` exactly where
  transformers opens each file (modeling_utils.py:38 and :4620-4626). It keeps the GPU weights from being held twice;
  it doesn't help the table.

## Checked so far

- The first-load check on the tiny Qwen4, on Windows and on the GEEKOM's CPU (GPU hidden): it loads through the port,
  generates, and reports memory and where the weights went.
- The job scripts' own checks, with the supervisor's new pattern: 29 of 29 pass on the GEEKOM.
- The loading code behind "Load memory" was read in transformers 5.27.1 and accelerate on 2026-12-15. Its numbers are
  estimates until the first load measures them.
- The run script parses (`bash -n`). Its chat and GPU steps can't be tried while the chat is on, so they run for the
  first time with the run itself; each one stops the run, and turns the chat back on, if it fails.
