# E357 verified source handoff

This standalone stage points at the original exact E332 stage and inherits its E322 source and Flash decoder. The only stages it reads from the previous run are the safe E332 aggregate and read-only authorization, the selected 20 E322 final receipts, and their authenticated final tensors. The original E322 held scope remains closed. The new source parser reconstructs every fresh generated role, hashes both carriers, and matches only their exact duplicate inventory against the old development original and swap. It reports counts and sealed commitments.

## Local replay

Run python -B fixture_e357.py and python -B fixture_stage_e357.py --e332-stage E332_STAGE on a host with Torch and NumPy. The local receipt is E357_CPU_GENERATED.safe.json. These tests exercise a positive synthetic SDPA operand example, locality and signed-zero-safe transpose parity, all four actual inherited CPU decoder families with the first and last complete B64 grid, full fresh-source reconstruction, and a synthetic 20-cell paired reducer. They load no fitted checkpoints. CUDA eligibility still depends on its physical canary.

## Scheduler stages

Set STAGE and E332_STAGE to exact absolute source directories. PIN is the SHA-256 of this stage's E357_STAGE.sha256. The generated canary runs under UF DSI on one L4. It writes safe output at a new owner-controlled path.

    sbatch "$STAGE/e357_canary.sbatch" "$STAGE" "$PIN" "$E332_STAGE" --output "$CANARY"

After useful physical admission, set CANARY_PIN to that receipt's SHA-256. E332_RESULT and E332_AUTH refer to the owner files pinned in the protocol. E322_FITS is the original directory with the fixed 60 fits. CELLS is a separate empty owner-only output directory. Respect any other GPU jobs before taking the allowed placements.

    sbatch "$STAGE/e357_cells.sbatch" "$STAGE" "$PIN" "$E332_STAGE" "$CELLS" \
      --canary "$CANARY" --canary-pin "$CANARY_PIN" --e332-result "$E332_RESULT" \
      --e332-authorization "$E332_AUTH" --fits "$E322_FITS"

Use the CPU wrapper after every array entry is complete.

    sbatch "$STAGE/e357_reduce.sbatch" "$STAGE" "$PIN" "$E332_STAGE" \
      --canary "$CANARY" --canary-pin "$CANARY_PIN" --e332-result "$E332_RESULT" \
      --e332-authorization "$E332_AUTH" --cells "$CELLS" --output "$RESULT"

The terminal file retains the 12 fixed cluster means on the owner host. The safe final result has condition-wide absolute summaries, fixed and crossed paired intervals, named preregistered decisions, and provenance, with no per-record arrays or fitted assets. Only this aggregate should be collected. Output gates do not revise the original E322 status.
