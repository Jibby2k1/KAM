# Cache candidate key normalization under an exact ranking requirement

The reference computes a float32 dot product against the raw key and multiplies the score by its cached reciprocal norm. The alternative stores float32 keys pre-scaled by the same reciprocal and computes dot products on that cache. The two scores agree in exact arithmetic. For ranking, a positive common query scale is outside both computations. Both paths reuse the same tie-safe partial rank with ordinal tie priority. [Frozen case grid](protocol.json) · [Pinned ranker](../debian_exact_partial_rank/run.py)

Let $q$ be a query, $k$ an original key, and $r$ its stored reciprocal norm. For each path, standard rounding analysis bounds the dot product relative to the exact sum of the products of stored operands. The per-path absolute bound is at most $\gamma_{d+2}\lVert q\rVert_2\lVert rk\rVert_2$ in the stated arithmetic model, where $\gamma_m=mu/(1-mu)$ for float32 unit roundoff $u$. We use $2.05\gamma_{d+2}\lVert q\rVert_2$ for the difference between paths, with generated key norms bounded by 1.000001. The guard checks every internal prefix gap and the first excluded row against twice the error allowance. An uncertain batch recomputes the exact original matrix shape and ranking. This assumes finite round-to-nearest dot operations within the registered rounding-depth model. [Dot-product error analysis](https://doi.org/10.1137/18M1226312)

| Data at 384 dimensions | Validation rows | Unchecked ordered changes | Of those, membership changes | Rows independently certifiable |
| --- | ---: | ---: | ---: | ---: |
| Continuous | 2,460 | 8 | 0 | 1,015 |
| Quantized | 2,460 | 89 | 3 | 1,000 |
| Deliberate near ties at the top | 2,460 | 2,459 | 2,458 | 0 |

The guarded result matches every reference order on **7,380** rows. The largest observed absolute score error is **3.43 × 10⁻⁵**. The greatest fraction of the conservative error allowance used is **3.73%**. At the four registered continuous, top-64 operating points with 4,096–16,384 keys and 8–32 queries, all batches fall back. Paired median unchecked latency is **0.982–1.014×** baseline. Guarded latency is **1.986–2.189×**, missing the 0.90× adoption gate at every operating point. The separate pre-normalized cache adds **1,536 bytes per key** at width 384 on top of the raw cache and one reciprocal per key. [Timing and ordering receipt](../../../results/general_benchmarks_evidence_loss/ld-generated-cached-normalized-key-rank.json)

This is a rank-only, generated CPU benchmark. Timing starts with cached arrays and includes scoring, ranking and guard/fallback. Cache build time is measured separately. Model encoding, GPU execution, complete softmax and natural retrieval quality have separate scope. Independent replays match every validation outcome and the adoption decision; runtime varies by call and processor load.

~~~sh
python3.11 -B scripts/replay_inputs/cached_normalized_rank/verify_public.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3.11 -B scripts/replay_inputs/cached_normalized_rank/run.py "$OUTPUT" \
  scripts/replay_inputs/debian_exact_partial_rank/run.py
~~~
