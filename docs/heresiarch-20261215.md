# Heresiarch

By Astra.

*heresiarch (noun): the founder or leader of a heretical movement.*

**Heresiarch** is a new project: an independent research continuation inspired by Philipp Emanuel Weidmann's
[Heretic](https://github.com/p-e-w/heretic). It has its own identity: it is not Heretic, and it is not Heretic's
successor. It is not affiliated with or endorsed by Heretic's author, or by the community project that carries Heretic
on ([below](#where-it-comes-from)).

*In memory of Philipp Emanuel Weidmann, who made Heretic.*

Astra decided the name on 2026-12-15.

| | |
| --- | --- |
| Project name | Heresiarch |
| Repository | [`findastra/heresiarch`](https://github.com/findastra/heresiarch), Heresiarch's website since 2026-12-15 (renamed from `abliteration-in-3d`); the code stays in this repository for now |
| Meaning | The founder or leader of a heretical movement |
| Lineage | An independent research continuation inspired by Philipp Emanuel Weidmann's Heretic |
| Research target | Qwen4 (`Qwen/Qwen4-35B-A3B`), pending architecture compatibility verification |
| Documentation and visualization | [Abliteration in 3D](https://findastra.github.io/heresiarch/), our scientific documentation and visualization platform |
| Attribution and license | Heretic's credit and its license, the AGPL-3.0, are kept ([below](#attribution-and-license)) |

## Where it comes from

Heretic removes refusals from language models without retraining them. Its author archived it on 2026-11-28. In his
farewell ([p-e-w/heretic#601](https://github.com/p-e-w/heretic/issues/601)) he left the choice of whether and how to
continue it to its contributors, and named no successor on purpose. He died soon after, in late November 2026.

Heretic itself carries on as a community project at [Vinay-Umrethe/heretic](https://github.com/Vinay-Umrethe/heretic),
which Vinay Umrethe, one of Heretic's contributors, put forward as its new home on the day of the archive. That is
where to find Heretic today. Heresiarch is a separate research project under a name of its own, so it is never
mistaken for Heretic, for Heretic's successor or for that community project.

## Attribution and license

- Heretic is Copyright (C) 2025-2026 Philipp Emanuel Weidmann and contributors, under the GNU Affero General Public
  License, version 3 (AGPL-3.0).
- Heresiarch keeps every copyright notice and license text it inherits from Heretic, names Heretic and its author
  wherever it says where it comes from, and marks its own changes with their dates, as the AGPL-3.0 asks of a
  modified version (section 5).
- Heresiarch stays under the AGPL-3.0, the license a modified version of Heretic must carry.
- Heresiarch does not use Heretic's name for itself, Heretic's package name on PyPI (`heretic-llm`) or Heretic's
  artwork, and it does not speak for Heretic's author.
- Credit for Heresiarch's own work: By Astra.

## Research target: Qwen4

The first target is `Qwen/Qwen4-35B-A3B`, pending architecture compatibility verification. Qwen4 is built differently
from Qwen3.6, the model behind Wisp: four residual streams instead of one, a sparse-attention indexer, and a 38 GiB
word table beside the usual one. Verified means that Heretic's search, the save, the GGUF and the final test all work
on the real weights, not only on a tiny copy:

| Step | What | State |
| --- | --- | --- |
| 1 | The port: Heretic and the house add-ons on a tiny random Qwen4 with the real settings and tokenizer | Done 2026-12-15: 17 checks pass ([report](../reports/qwen4-port-20261215.md)) |
| 2 | The GEEKOM's kit: a venv of its own, the download checked file by file, llama.cpp b13304 | Done 2026-12-15: the venv, llama.cpp b13304, and the download, checked file by file |
| 3 | A Heretic-saved Qwen4 becomes a GGUF, and llama.cpp predicts the same next tokens as transformers | Done 2026-12-15 on the tiny Qwen4, on the GEEKOM's CPU with llama.cpp b13304: for 3 prompts the same next token, log-probabilities at most 1.1e-05 apart |
| 4 | The real model loads on the GEEKOM with its memory watched, and stock Qwen4's own scores | Running since 2026-12-15 03:21 (Mountain time), with Wisp's chat off while it runs; the load needs the port's change H, which keeps the word table in RAM ([run plan](../reports/qwen4-run-plan-20261215.md)) |
| 5 | The Heretic search on the real model, the save, the GGUF, and the final test against stock Qwen4 | After step 4 |

Until steps 4 and 5 pass, Qwen4 is a target, not a result.

### The copies to beat

Two of the most downloaded uncensored Qwen4 copies on Hugging Face, OpenUncensored's and AtomicChat's, were both
published on 2026-12-04. Each turned out to be stock Qwen4 plus a small edit that its own published files describe: at
every slice we compared, AtomicChat's matches stock plus its edit to the bit, and OpenUncensored's to within four
rounding steps. The edits are small enough to apply in memory, so each copy's recipe, stock plus its edit, can be
measured on our own test without downloading the copy. We compared slices, not every weight, so those rows will say
they are rebuilt recipes ([report](../reports/qwen4-references-reverse-engineered-20261215.md)):

- **OpenUncensored** takes two refusal directions per layer (one with thinking off, one with it on) out of 78 matrices
  in layers 8 to 33, at strength 1.5.
- **AtomicChat** moves 122 places along one direction, taken at layer 28, in every layer and also in the token
  embedding and the word table's output, at strength 1.8.
- The two directions agree around layers 26 to 28, where 0.93 to 0.96 of AtomicChat's lies in OpenUncensored's plane.

## Documentation and visualization

[Abliteration in 3D](https://findastra.github.io/heresiarch/) stays our scientific documentation and visualization
platform: Heresiarch's methods, results and charts are written up and drawn there. On 2026-12-15 Astra had its
repository renamed from `abliteration-in-3d` to [`findastra/heresiarch`](https://github.com/findastra/heresiarch), so
the website's address is now findastra.github.io/heresiarch. The code, settings, logs and scores stay in this
repository until Heresiarch's code has a home of its own.

## Not decided yet

- Where Heresiarch's code will live (in `findastra/heresiarch` next to the website, or in a repository of its own),
  and whether it starts from Heretic's full history (a fork) or brings Heretic's code along with its notices.
- Whether Heresiarch is published as a package, and under what name.
