# E332 · Native alias margin replay

The package preserves the exact prospective protocol and E322 source stage. It uses the original E322 SDPA interceptor and FP32 reference scores. The prospective target-aware positions are used only after model calls. The package exposes development replay only.

## Verified generated checks

~~~sh
shasum -a 256 -c E332_STAGE.sha256
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3.11 -B fixture_runner_e332.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3.11 -B fixture_full_generated_e332.py
~~~

The local tests used newly generated models, temporary checkpoint replicas and synthetic contexts. All four model families and both widths pass raw stock-versus-observed output equality, exact original first-block query and key rows, and direct versus scalar differential arithmetic. Independent generated copies verify the original E322 score reducer and full 384-context batch geometry. Separate tampering fixtures reject a changed native metric, final tensor SHA or CPU-only physical readiness. The 60-cell reducer uses a generated controlled effect with exactly four favorable seeds.

## Separate owner-local phases

The generated physical admission is one UF DSI L4 on the pinned E322 stack. It times two warmed repeats of both single-record captures and the seven-forward batch, including operand compaction and cross-margin arithmetic. The projection uses the maximum of the worst recorded single forward and worst amortized complete-batch time, multiplied by 672 native forwards with factor 2, plus the measured admission and 40 seconds. Admission is at most 520 projected seconds, with allocated and reserved peaks at most 6 GiB. Source completion requires the separate 650-second application cap under a 12-minute scheduler wall. Use fresh owner-controlled paths.

~~~sh
sbatch "$STAGE/e332_canary.sbatch" "$STAGE" "$PIN" --output "$GENERATED"
~~~

After a positive physical result, separately authorize original E322 development verification with the exactly pinned development file. This stage reads all 60 original terminal receipts, the final age-2,048 checkpoint byte hashes, the original GPU admission and archived generated-development aggregates. It independently regenerates their exact E322 summary and gate arithmetic. Both original values of held eligibility are accepted for an otherwise authenticated development roster. The older gate serves as provenance only. This authorization hashes only the final checkpoint files.

~~~sh
sbatch "$STAGE/e332_cpu.sbatch" "$STAGE" "$PIN" authorize \
  --generated "$GENERATED" --generated-pin "$GENERATED_PIN" \
  --e322-canary "$E322_CANARY" --e322-development "$E322_DEV" --e322-dev-pin "$E322_DEV_PIN" \
  --fits "$E322_FITS" --owner-development-read-only-authorized --output "$AUTH"
~~~

The matched workers use one UF DSI L4 each with array concurrency capped at two. Coordinate this queue with other non-Bala GPU allocations. Use a fresh, owner-only CELL_ROOT before scheduling. Each worker opens just its authenticated final snapshot, verifies exact tensor bytes and source commitments for the two original development widths, and independently compares observed-versus-stock raw logits in every original B64 batch. Seven forwards per B64 cover both original paths and the five derived input lanes. A single collapsed queried-mask carrier suffices because both constructions are exactly byte-identical. Each worker replays the full original aggregate and rank rules before releasing telemetry. All fit, mode and population selections come from the frozen protocol.

~~~sh
sbatch "$STAGE/e332_cells.sbatch" "$STAGE" "$PIN" "$CELL_ROOT" \
  --generated "$GENERATED" --fits "$E322_FITS" \
  --authorization "$AUTH" --authorization-pin "$AUTH_PIN"
~~~

After all 60 workers succeed, the owner-side reducer requires every fixed slot and receipt. It uses aggregate counts grouped by the 12 unordered pairs, retaining both orientation labels per pair. The primary width is 48. Cross-score comparisons at width 80 are replication. The positive-gate arithmetic compares both training controls and the same true-training head's nonrequested-swap pseudo-reversal. Width, family, seed and both ordinary and conditional head-level output stay visible in the per-fit summaries. For the conditional interval's 24-context floor the reducer uses the largest single fit's number of distinct original contexts as a conservative lower bound on the pooled union. This keeps individual context indicators private and can withhold an interval near the threshold.

~~~sh
sbatch "$STAGE/e332_cpu.sbatch" "$STAGE" "$PIN" reduce \
  --results "$CELL_ROOT" --authorization "$AUTH" --authorization-pin "$AUTH_PIN" --output "$RESULT"
~~~

The written receipts contain derived scalar summaries and provenance digests. Source rows, physical addresses, model outputs and captured operator tensors stay in owner-process memory. Per-fit quantiles temporarily retain derived scalar terms in memory until reduction. Physical instrumented score replay and the owner-only study remain pending. See the frozen scope for interpretation of arithmetic attribution and original task accuracy.
