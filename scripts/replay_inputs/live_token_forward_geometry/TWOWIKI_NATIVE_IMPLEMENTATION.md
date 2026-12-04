# Native scoring and isolated owner reduction

This implementation measures the frozen 2Wiki endpoint comparison from the precision protocol using the existing mirrored wire. The three matched original Llama fits use updates 64, 128, 192 and 256 of top-four linear and SiLU. The GPU worker sees opaque prompt rows and two option token IDs. It receives separately authenticated fit-only checkpoint metadata and the frozen model. The 2Wiki owner truth and archived outcome scores stay outside the scorer.

## Technical checks and costs

Each fit task hashes the four registered model shards and authenticates original fit and checkpoint receipts, tokenizer and chat-template assets, four native sites and archived stack initialization. It uses the original read-only dispatch observer on unpadded and uncached batch-one prefill. The observer records represented FP32 pre-selection words and actual emitted top-four indices. It verifies the selected score words and agreement with the native post-selection mask.

Each arm and age runs both presentations of the family containing the shortest token row and the family containing the longest row among remaining families. Ties resolve by ascending tape ordinal. Those four presentations each run unobserved once and observed twice. Raw A/B FP32 words agree off and on, and repeated observed score words, physical indices and legal masks agree bit for bit. The first observed run contributes the ordinary checkpoint tape. All three fits and their eight states must satisfy these conditions.

Each fit emits eight owner-only ARM-AGE.private.npz files and one receipt.safe.json inside an atomic twowiki-native-SEED directory. The following four arrays use immutable blind wire order.

| Array | Dtype | Shape |
| --- | --- | --- |
| offsets | int32 | [2N+1] |
| scores | float32 | [sum(W),4,4] for token, layer and head |
| top | int16 | [2N,4,4,4] for presentation, layer, head and selected physical index |
| logits | float32 | [2N,2] raw A/B projection |

For N families, one fit uses **8 × (2N+8)** forwards. At the 167-family source ceiling this is **2,736 per fit or 8,208 total**. The 24 uncompressed tapes use **24 × (64 × sum(W) + 140 × 2N + 4)** bytes plus NPZ headers. At 334 prompts averaging 600 or 850 tokens, this is approximately **295 or 417 MiB**. The actual widths and resource costs remain unmeasured. The NPZ files stay owner-side on HPG.

## Owner grade and decision

Two independently materialized handoffs must reproduce the same safe, blind and owner artifact bytes in physically separate directories. The grader authenticates externally pinned accounting rows for three distinct successfully completed one-GPU job allocations. It authenticates all terminal receipts, fit commitments and all 24 scores, exact shapes, finite words, widths, and legal native distinct highest-four memberships before reading the owner orientation. The owner rows then undergo exact family identity, full-roster accounting, mirror reversal, role mask and matched token-word checks.

Within each layer/head row, each annotated gold token is compared with each same-article null token. A win is one and a tie a half. Averaging over the 16 rows and both orders gives one score per fixed fit, arm, age and component. The unlinked primary is the mean of the 64-to-256 SiLU change minus its paired linear change. Each held component and each fixed fit has equal weight. The 95% interval uses 20,000 whole-component draws from NumPy PCG64 seed 901237 and keeps both mirrors, all states and the three fits together. Linked families have separate descriptive paired draws. The implementation produces no combined estimate.

Report every fit and paired-fit mean trajectory, including absolute endpoint levels. Descriptive metrics include each span rank against the same foil, their difference, global gold rank, native gold and null top-four presence, tie frequency, signed choice margin and strict both-order accuracy. Answer ties fail. Common strictly increasing transformations of represented within-document scores preserve direct rank whenever ordering and tie classes survive. Highest-four access depends on the other legal keys. These passive measurements do not establish causal evidence use.

A lower 95% bound above zero supports a positive direction. An upper bound below +0.25 points excludes that size of positive change. Both statements can hold for a resolved smaller positive change. A lower bound at or above the target supports the stronger practical-size claim. An interval spanning both zero and the target is inconclusive. Family-level uncertainty remains conditional on the fixed fits and admitted source scope.

## Staging

The worker wrapper checks the original HPG evaluator manifest from the prior observation stage against the archived checkpoint work tree. It also authenticates the complete 27-file KAM Python import closure from the original training commit 214eb3d2ec08d4e699530f07d46cc981698c2f8f. The staged runtime contains only those exact source files. Those verified import paths precede the environment; the worker confirms the paths before importing the model helpers. The launcher reads the original evaluator file checksum manifest and the archived fit receipts and weights. It does not read historical HotpotQA data or outcomes.

Stage this directory with its SOURCE.sha256 and archived-native tree. Copy only the independently verified blind panel wire into the staging worker directory (directory mode 0700, file mode 0600). The original source, render, precision and native protocols all have independently pinned bytes. The blind wire must match the exact source preflight and selection commitment, and the fixed roster is 148 unlinked plus 19 linked components. The owner grader stays at its own location. Request a single independently resolved Slurm task accounting line with JobIDRaw, State, ExitCode, AllocTRES, Account and Partition using parsable-2 output.

    umask 077
    python3.11 -B fixture_native_forward.py

    # Supply the project-approved HPG resources and array indices on submission.
    native_forward.sbatch "$worker_stage" "$source_manifest_sha" "$native_protocol_sha" "$approved_wire_sha"

    sacct -n -X -P -j "$job_selector" \
      -o JobIDRaw,State,ExitCode,AllocTRES,Account,Partition > "$accounting"

    python3.11 -B reduce_native_forward.py \
      --protocol "$native_protocol" --protocol-sha256 "$native_protocol_sha" \
      --source-manifest "$worker_stage/SOURCE.sha256" --source-manifest-sha256 "$source_manifest_sha" \
      --fit-authority "$original_fit_authority" --panel "$panel" "$panel_replica" "$common_handoff_sha" \
      --fit 731201 "$fit1" "$fit1_safe_sha" "$fit1_job" "$fit1_accounting" "$fit1_accounting_sha" \
      --fit 731211 "$fit2" "$fit2_safe_sha" "$fit2_job" "$fit2_accounting" "$fit2_accounting_sha" \
      --fit 731221 "$fit3" "$fit3_safe_sha" "$fit3_job" "$fit3_accounting" "$fit3_accounting_sha" \
      --out "$owner_result_dir/native-forward.safe.json"

The final receipt includes aggregate job, protocol and digest metadata. Family identities, token words, per-example scores and owner role tapes remain outside the released artifact.

The generated fixture exercises an exact cutoff tie independently at all 16 sites. Either physical tie selection can have the same represented score rank. The hit measure follows the recorded index and changes accordingly. Replacing a strictly higher selected key by a second cutoff-tied key fails integrity. Separate generated tests check positive and negative zero tie treatment, exact order and coverage admission, and replayed component bootstrap intervals against a direct independent calculation.

The historical Python runtime is the exact local import closure at KAM revision `214eb3d2ec08d4e699530f07d46cc981698c2f8f`. Place the historical files under the listed `archived-native/` paths and verify the listed digests. The full submitted packet additionally used exact `native_scores.py`, `fit_probe_layout.py`, `run_fit_probe.py` and fit authority from the earlier archived-run directory. [Historical closure list](twowiki-archived-native-manifest.txt) · [GPU packet manifest](twowiki-native-runtime-manifest.txt) · [Owner grading launcher](owner_grade.sbatch)
