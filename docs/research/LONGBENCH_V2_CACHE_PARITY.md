# Does the copied cache check transfer to 8K LongBench v2 inputs?

On 63 blind QuALITY articles, the copied suffix check matched all observed full-Flash choices and reduced p95 versus replay on every close result. That panel supplies limited precision for rare failures. Fixed shared score shifts can cause both approximate calculations to agree on a different choice. Freeze the policy and test it on substantially more independent source groups from another six-domain publisher dataset. [QuALITY results, numerical counterexample, and sample limits](QUALITY_COPIED_CACHE_CHECK.md)

Use LongBench v2 questions at the same 8,192-token context cap as the matched reader comparison. Require four distinct option texts, equal input widths across all rotations, and a common prefix followed by at most 384 divergent tokens. Select one deterministic case per exact source hash. Hold out the eight eligible cases with the longest divergent suffixes for the existing forced-check numeric pilot and no policy fitting. Keep the remaining **440** eligible sources as test. Keep the original RTX long-band absolute pooled-logit radius of 0.28125 and the same untouched Llama 3 8B Instruct checkpoint. [Frozen prompt material](LONGBENCH_V2_MATCHED.md) · [Exact GPU evaluator](../../scripts/benchmark_kam_quality_cache_agreement.py)

Interleave the full batched Flash reference, standard copied K/V cache, shared prefix with full replay on close scores, and shared prefix with a copied suffix check before possible full replay. Run two repeats per question. The primary event is any disagreement between the fast guard and same-repeat full Flash in either repeat of a source. Count ties as part of the decision identity. Require **zero** source discrepancies and **at least 10% lower p95** than the full-replay guard. Report source-level exact binomial upper limits conditional on independent draws from the same serving population, and state that exact distinct source digests do not establish this assumption. Report timing and peak GPU allocations on RTX PRO 6000, with both kinds of replay included. [Independent-trial boundary in Lean](CacheParityRisk.lean)

## Held-out decision parity and latency

On **440** distinct source groups and **880** total requests, the copied-check guard failed both transfer gates. All nine discrepancies occurred inside its near-tie band and repeated on the second request. The guard issued 48 full replays. The full-replay guard issued 364 and reproduced every observed Flash choice set.

| Method | Sources with a changed choice set ↓ | p50 / p95 (ms) ↓ | Incremental peak p50 (GiB) ↓ |
|---|---:|---:|---:|
| Batched Flash reference | 0 / 440 | 1,758 / 1,763 | 3.63 |
| Standard copied KV | 23 / 440 | 536 / 578 | 4.52 |
| Shared KV with full replay on close scores | 0 / 440 | 508 / 2,253 | 1.90 |
| Shared KV with copied suffix check | 9 / 440 | 507 / 2,284 | 1.90 |

The faster check's observed source discrepancy rate was **2.05%**, with a one-sided 95% upper bound of **3.54%** under an independent common-population sample assumption. For the full-replay guard the corresponding upper bound is **0.68%**. The copied check's p95 was **1.38% higher** than the full-replay guard and **29.51% higher** than batched Flash, while retaining a **71.14%** median reduction against batched Flash. The two approximate paths reuse the same prefix. Agreement between them can miss errors common to both. These timings apply to the recorded RTX stack and the benchmark's sequential request harness. [Signed outcomes](../../results/general_benchmarks_evidence_loss/longbench-v2-cache-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/longbench-v2-cache-scheduling.txt)

## A replay-only p95 floor

The original two-part proposal changed the Flash choice set on **26 of 440** source groups. Every such change repeated. An exact selector that can return either that unchanged proposal or a serial full Flash replay must replay at least **52 of 880 requests**, above a 5% allowance. Counting the observed full-guard total only for those 52 requests and assigning zero latency to every other request still yields an empirical p95 of **2,221 ms**. The calculation assumes the same sequential replay path and uses the observed timings on this panel. A changed proposal or a different verifier can change that bound. [Finite replay argument](CacheParityRisk.lean) · [Paired replay timing calculation](../../results/general_benchmarks_evidence_loss/longbench-v2-cache-floor.json)
