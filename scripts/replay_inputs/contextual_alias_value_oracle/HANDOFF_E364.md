# E364 frozen oracle-read and value transplant

The design and source are frozen. The verified inputs contain generated 3,072 assessment and 768 calibration rows. Exact reconstruction finds zero matches against permitted E301, E322, E332 and E357 development carriers. The untouched E301/E322 assessment roles remain closed. Earlier nonrequested-bit donors qualify on 2,464 assessment rows. The other 608 use a later nonrequested bit and test the exact causal invariance of the earlier V. All four real frozen model-family implementations passed local generated path checks using initialization, including both mirrors and exact stock/copy/zero-delta output and Q/K/V locality.

The physical study supplies an exact earlier bit-stream address at the second-block final head-0 read, compares target/sham, swaps native V from the matched one-bit donor at the same slot, and replays the same target/sham attention-induced residual perturbation after FF plus auxiliary. The late replay preserves the original computational branches and sends its changed last-row residual through final normalization and the original two-class head. Separately report native full rank/probability, directional and strict output behavior, and a calibration-frozen paired V readout. Running the generated physical canary alone opens no fitted model, held artifacts, or old predictions. Physical BF16 validation is pending.

## Local replay

Use Python 3.11 with Torch and NumPy. Bind the exact E357/E332 source stages and the sealed safe E357 aggregate. Check the new source manifest before invoking the local replay.

    shasum -a 256 -c E364_STAGE.sha256
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.11 -B fixture_e364.py \
      --e357-stage "$E357_STAGE" --e332-stage "$E332_STAGE" \
      --e357-result "$E357_RESULT" --output "$NEW_CPU_RECEIPT"

The test verifies 16 generated real-decoder B64 grids, two complete bit-identical repeats at every tested scope, rational positive and negative intervention witnesses, exact source reconstruction and role restrictions, calibrated probe arithmetic and an on-disk complete synthetic 20-cell reducer with missing/incomplete terminal rejection. The canonical reference receipt is E364_CPU_GENERATED.safe.json. Replays on different torch/platform stacks may have tiny floating-point reference maxima.

## Physical one-card admission

The CPU fixture and scheduler wrappers produce only local outputs. The operator owns HPG staging and scheduler actions. Use isolated owner-only output directories and exact read-only dependencies. The source tarball excludes all runtime tensors, raw generated token wires and older study outcomes. E357_RESULT points to the sealed predecessor safe aggregate named in the new manifest and protocol.

    PIN="$(sha256sum "$STAGE/E364_STAGE.sha256" | cut -d ' ' -f 1)"
    sbatch "$STAGE/e364_canary.sbatch" "$STAGE" "$PIN" \
      "$E357_STAGE" "$E332_STAGE" "$E357_RESULT" --output "$CANARY"

E357_STAGE needs its exact legacy manifest, prospective protocol and Python sources. E332_STAGE is the unmodified E332 source stage with its pinned E322 and E301 dependencies. Safe E357 aggregate SHA is 1258f93c00c2a125f1bcc9dbd6dd077b518b4f41039033ae0157d6bd668a4549.

The canary uses one UF DSI L4, original CUDA 12.8 and Torch 2.8 BF16/Flash stack, both orientations, and two warmed repeats per family/orientation. Requires exact raw and edited repeats, real parser/coordinate readiness, full locality, ≤6 GiB peak allocator reservation, and projected ≤520 seconds per model cell. Model cells use matching original one-L4 configuration and fail the whole cell on any run-scope or fidelity issue.

## Conditional matched array and safe reducer

The array stays blocked until the physical canary passes and the operator authorizes the exact original E332 safe result and authorization plus the original E322 fit directory. The exact selected 20 final receipt, checkpoint byte, and tensor pins are inherited from E332. Jobs use up to two non-Bala L4 slots. Adjust downward for available site quota. Capping below two leaves the exact model roster unchanged.

    CANARY_PIN="$(sha256sum "$CANARY" | cut -d ' ' -f 1)"
    sbatch "$STAGE/e364_cells.sbatch" "$STAGE" "$PIN" \
      "$E357_STAGE" "$E332_STAGE" "$E357_RESULT" "$CELLS" \
      --canary "$CANARY" --canary-pin "$CANARY_PIN" --e332-result "$E332_RESULT" \
      --e332-authorization "$E332_AUTH" --fits "$E322_FITS"

After all 20 exact array tasks complete successfully, run the CPU aggregate and collect only its one final aggregate receipt. Terminal cell files retain component sums and denominator data owner-local.

    sbatch "$STAGE/e364_reduce.sbatch" "$STAGE" "$PIN" \
      "$E357_STAGE" "$E332_STAGE" "$E357_RESULT" \
      --canary "$CANARY" --canary-pin "$CANARY_PIN" --e332-result "$E332_RESULT" \
      --e332-authorization "$E332_AUTH" --cells "$CELLS" --output "$RESULT"

The final aggregate contains all fixed-cohort absolute means, fixed-seed and crossed uncertainty, preregistered judgments, conditional denominator counts and useful measured fidelity/clock limits. It contains neither per-case rows/scores nor checkpoints. Original E322 held decisions stay frozen.
