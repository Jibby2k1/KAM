# E377 frozen address readout development stage

This package contains the generated source projector, a generated-only canary, and the optional 20-cell development runner and aggregate. The prospective design is unchanged. The source projector generates only its two development roles and writes their reader and scorer arrays to distinct owner-only directories. It replays fixed historical development or calibration generators from E301, E322, E332, E357 and E364 for exact overlap checks. It never invokes E322 rounds 9 or 10, any historical held role, or a new final carrier. The canary uses fresh random initialization. It requires never opening checkpoint weights or either held role. This archive contains source and documentation only.

## Numerical and custody details

Address scores use binary64 and the exact six native candidate positions. A top margin at or below 0.00001 abstains. The hard lane then preserves that row’s original native output. It gathers the original V for an admitted address and alters only batch row, second block, final query, head 0. The CPU-generated canary checks exact stock, capture, mixed and full abstention, original Q/K and untouched parameters across four original architecture families. The earlier keys are checked under both late query and glossary edits. The first-block exact header-swap collisions are a registered structural control. Score-only crossed Q/K interventions are a separate eventual assessment. They are not native value-path evidence.

The objective uses dimension-matched regularized address cross-entropy, a zero start and at most 250 FP64 L-BFGS iterations for each fixed regularizer. An invertible linear preconditioner from the zero-start fit-only objective Hessian changes optimizer coordinates. The original objective, penalty, gradient norm gate and regularizer selection are all audited in raw coefficient coordinates. A direct raw-coordinate generated solver hit its iteration cap on the smallest regularizer. The preconditioned fresh-init full B64 fixture reached the registered gradient tolerance on every one of the twelve fits without examining trained checkpoints. Development can stop with explicit failed-gradient output. The calibration gate uses exact integer counts for the 90% and +70-point decisions and requires four favorable seeds.

The preliminary homogeneous source controls and shape-matched CPU solver readiness are local evidence only. One separately executed, exact inherited L4 canary is required before actual checkpoints open. The physical canary uses the same BF16/Flash runtime and fixed B64 × width 48 as E322, two separately warmed phase clocks and a conservative 630-forward estimate with a measured full-shape CPU solver term. It requires projected 520 seconds and at most 6 GiB CUDA reserved, with 650 application seconds and a 12-minute Slurm wall. Actual development uses 90 fit and 36 calibration capture batches plus 72 oracle/sham calibration batches. No final command exists in this stage. The reducer requires the exact 20 terminal identities and all private coefficient hashes, and explicitly cannot grant final permission.

## Owner handoff

Local and owner commands use exact unmodified E364, E357 and E332 source trees with manifest hashes already fixed in the runner. Bind the E364 safe aggregate to SHA256 `98de853cb110e4f4874f9808b9e3d8f2fa11f4046e91bc7119ca891678b71f4d`. Bind the E357 aggregate to SHA256 `1258f93c00c2a125f1bcc9dbd6dd077b518b4f41039033ae0157d6bd668a4549`. For the optional actual development matrix, the E332 safe result must have SHA256 `67bd5365b59dfc9d12d4c4550ff3d2dd4db8074c2d7f4f5f1bbe279478e603e3`, the E332 owner authorization must have SHA256 `428fc41a94efc877962ca90e32cea9d8fbfdb1df09732c4048b084202ebdcc11`, and the exact older E322 owner fit directory is required by each worker. The `roster` command verifies the original immutable authorization without touching weights. Every optional worker additionally verifies its source receipt JSON, native checkpoint file SHA and freshly reloaded tensor SHA.

    PIN=$(sha256sum "$STAGE/E377_STAGE.sha256" | cut -d' ' -f1)
    ARGS=("$STAGE" "$PIN" "$E364_STAGE" "$E357_STAGE" "$E332_STAGE" "$E364_SAFE" "$E357_SAFE")
    AUTH=(--e332-result "$E332_SAFE" --e332-authorization "$E332_AUTH")

    bash "$STAGE/launch_e377.sh" source "${ARGS[@]}" --output "$NEW_DEVELOPMENT_SOURCE"
    bash "$STAGE/launch_e377.sh" roster "${ARGS[@]}" "${AUTH[@]}" --output "$ROSTER_SAFE"
    sbatch "$STAGE/e377_canary.sbatch" "${ARGS[@]}" --output "$CANARY_SAFE"

With a positive, validated physical receipt and owner authorization, the prospective development-only matrix is callable with two non-Bala workers maximum. The source and cell paths are physically separate. Create the parent of each fresh output and the empty cell root once. Keep the source arrays, exact checkpoint bytes and coefficient files in owner custody.

    SRC_PIN=$(sha256sum "$NEW_DEVELOPMENT_SOURCE/source.safe.json" | cut -d' ' -f1)
    CAN_PIN=$(sha256sum "$CANARY_SAFE" | cut -d' ' -f1)
    READY=(--source "$NEW_DEVELOPMENT_SOURCE" --source-pin "$SRC_PIN" --canary "$CANARY_SAFE" --canary-pin "$CAN_PIN")
    sbatch "$STAGE/e377_dev_cells.sbatch" "${ARGS[@]}" "$CELLS" "${AUTH[@]}" "${READY[@]}" --fits "$E322_FITS"
    bash "$STAGE/launch_e377.sh" dev-reduce "${ARGS[@]}" "${AUTH[@]}" "${READY[@]}" --cells "$CELLS" --output "$DEV_AGGREGATE"

The final effect is conditional on 12 paired identity components and five fixed paired fits. A development pass authorizes independent review of a different final stage. It supplies neither a contextual-key claim nor evidence outside this generated task.
