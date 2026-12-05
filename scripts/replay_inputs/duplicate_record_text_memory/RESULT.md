# Source-aware memory prevents exact copies from distorting text predictions

Grouping copies by their known record identity reduced held PG-19 byte log loss by **0.04603 [0.03961, 0.05299] nats per byte** versus flat memory when one record was represented by 16 instances and the cache proposed different bytes. The improvement holds for all three matched L4 fits. On untouched PG-19, both cache arms lower loss by about **0.151 nats per byte** versus the memory-free decoder. Their clean scores nearly coincide. Adding prefix memory supplies the clean prediction gain, while grouping protects that prediction when storage repeats one record.

![Four plots show held next-byte learning, copy-count effects, full probability movement and the effect of whether a copied byte matches the target.](../../../docs/demo/media/duplicate-record-text-memory.png)
## How the comparison isolates copying

The base decoder predicts bytes from an unchanged prefix. Each cache record points to an older offset in that prefix and uses the next byte after that older offset as its value. The cache can read that value only after it is already visible. The same record can appear more than once in the cache, but the training and evaluation interventions leave every text byte, absolute position and target fixed. The clone is selected from visible prefix bytes and the query position. It does not use the true next byte. When the cache's candidates all agree on a byte, cloning one record cannot change the predictive distribution. This is the matched sham.

Both cache models and the memory-free decoder train from the same initial function and have the same trainable parameter count. All three see a matched WikiText tape in each of three paired seeds. The memory-free control uses five active coefficients for prefix-conditioned temperature. The caches use their five coefficients to learn match strength, recency and the interpolation gate. The fit receives no indication of which test book or future continuation is being scored. We report full-distribution movement, clean proper score and the signed change in assigned probability separately. The primary grouping test is an exact-copy intervention with known identities; it leaves the reliability of near-duplicate or conflicting metadata untested.

The held source is PG-19's public test partition. Each of its 100 books contributes 32 nonoverlapping 129-byte windows, chosen before learning. None of the selected windows exactly coincides with another selected window or a window in the pinned WikiText train, development or historical test tapes. The 409,600 targets are evaluated as published bytes. The retained text includes the publisher's CRLF line endings. Byte perplexity here exponentiates nats per byte and has a different denominator from the full-book word-level PG-19 benchmark. We also replay an unchanged WikiText test and a simple count reference trained on the exact same next-byte targets. [PG-19 publication and benchmark definition](https://github.com/google-deepmind/pg19) · [Nearest-neighbor language-model interpolation](https://arxiv.org/abs/1911.00172)

## Held outcomes

Each of nine L4 fits trains **45,905 parameters** for **2,097,152 next-byte targets**. Intervals pair books or articles, averaging the three fit effects before resampling at the source level. They describe uncertainty over the held texts conditional on the fitted seeds. Each seed's effect and every checkpoint are in the aggregate. [Fixed design](PROTOCOL.md) · [GPU outcomes and intervals](summary.safe.json)

| Untouched source | Targets | Memory-free NLL | Flat memory NLL | Grouped memory NLL | Recent-context counts NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| PG-19, 100 books | 409,600 | 2.97901 | 2.82784 | 2.82781 | 3.38644 |
| Historical WikiText, 61 articles | 1,272,448 | 2.10559 | 2.07029 | 2.07029 | 1.48009 |

On PG-19, byte perplexity is **19.6683** memory-free and **16.9083** with grouped memory. The grouped loss reduction over memory-free is **0.15120 [0.12732, 0.17890]**. On WikiText the analogous reduction is **0.03530 [0.03127, 0.03975]**. A count model using up to five recent bytes has the best WikiText loss in this comparison. It uses the same training byte exposures and a different storage budget. [Count method](COUNT_PROTOCOL.md) · [Three count receipts](count-results)

On PG-19's **34,705 conflict targets**, sixteen instances move the flat model's probability distribution by **4.94 percentage points** in mean total variation and raise its own loss by **0.04472 [0.03864, 0.05125]**. Four instances raise flat loss by **0.01246 [0.01024, 0.01478]**. When the copied record happens to favor the target byte, sixteen instances lower flat loss by **0.18499**. When it favors another byte, they raise loss by **0.11460**. The no-conflict sham changes loss by less than one billionth of a nat per byte. Grouping preserves predictions under every exact-copy dose. Applying the grouping operation to the trained flat weights restores that model's clean predictions exactly, so the correction does not require retraining. The corresponding sixteen-instance grouped advantage on WikiText is **0.02520 [0.02311, 0.02738]** across **99,368** conflict targets. [Copy doses, directions and shams](summary.safe.json)

The independent CPU repeat clears both criteria on the same splits. Its PG-19 sixteen-instance gain is **0.04605** and its clean gain over the memory-free arm is **0.15144**. All paired source denominators match across platforms. The early inactive-padding fixture failure was corrected before fitting, and both final CPU and CUDA fixtures verified causality and exact restoration. Lean verifies the direction and size of the clone-induced shift for a normalized read, its zero effect when values agree, and exact invariance under averaging identical masses within a known group. [Cross-device audit](cross-platform.safe.json) · [Worked derivation](COURSE_DERIVATION.md) · [Lean source](OriginMass.lean) · [Compiler and axioms](lean-verification.txt)

## Replay

All nine fits and nine held jobs completed on UF DSI L4 GPUs. Source preparation, sealing and count controls completed on UF DSI CPUs. No Bala GPUs were reserved. The verified HPG job IDs and timings are in the [scheduler receipt](hpg-accounting-receipt.txt). The public package contains only source manifests, code and aggregate outcomes. The frozen score rows are sums by anonymous source, arm, age, dose and slice.

Obtain the [prior pinned WikiText tape](../wiki_recurrent_byte_pretraining/SOURCE_METHOD.md) and run `capture_pg19.py` to verify the 100 original PG-19 books. Then use `pg19_panel.py` with the `raw` directory and the pinned tape. For standalone use, run from this directory with the repository plus `../wiki_recurrent_byte_pretraining` and `../raw_label_support` on Python's import path. These are the published modules used to define the base model and read the tape. Prep the panel and run `memory_fit.py fixture` before the fits. The checked [worker](worker.sbatch) and [job chain](submit.sh) document the scheduled stages. After fitting, run the seal stage before held. To reproduce the published scorecard and figure from the released group tallies:

```sh
tar -xzf gpu-group-tallies.tar.gz
python3 report.py results replay-summary.safe.json
cmp summary.safe.json replay-summary.safe.json
python3 plot.py replay-summary.safe.json replay-figure.png
```
