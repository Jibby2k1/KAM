# E340 isolated source and experiment components

This stage implements and verifies the registered geometry, intervention policy and decision arithmetic. It prepares the generated physical admission, using the same exact E320/E290 engine closure that was already pinned by E337. No GPU, native record, checkpoint file, fit, causal-development response tape or previous held role was used to build this stage.

## Local replay

Run these standard-library checks in this directory with Python 3.9 or newer:

    shasum -a 256 -c E340_STAGE.sha256
    python3 -B fixture_e340.py

The test assumes the archived E337 stage and safe aggregate are at the sibling paths already present in this checkout. Independently reconstruct the source receipt with explicit paths using source_e340.py. The aggregate contains no raw generation tape or learned outputs.

Source qualification shows 602 fresh development groups, of which 96 calibration, 192 assessment and 192 causal development are reserved. The fit support has 1,148 distinct groups and 2,450 eligible scalar tuples. The causal pool has 244 eligible exact level tuples. Probe rows are 1,536 and 3,072 respectively. All E337 historical directions and carrier hashes reproduce from source geometry. The new roles are mutually antipode-disjoint and do not contain any E320 held orientation or antipode. Unreserved E320 training-support directions can recur on the new registered fit support. Nine new RNG seeds are distinct from the public E290/E320/E337 seed inventory.

## Staged operational interfaces

- source_e340.py exposes the exact scoped input tensors, separated by purpose and with only safe hashes on its public CLI. step_e340.py can construct canary, fit or causal-development tapes under a new source domain, with no held mode.
- balance_e340.py computes the two policies from raw gradient Gram statistics and matches both to the exact independent native gradient norm. Symmetric branch selection rejects instrument pathologies before applying an edit, and tracks the executed updates with an exclusive denominator.
- step_e340.py calls the inherited predictor exactly once per update. It computes side gradients via observational autograd VJPs and maintains the original scalar loss/reduction. It checks the actual FP32 weighted gradient norm before use. The native comparator always uses the original full-coordinate squared reduction. Optional audit mode checks that the parameter values and persistent gradients are untouched by the VJPs and that the auxiliary term does not reach the causal prior.
- reduce_e340.py accepts only complete ordered assessment group squared errors, positive weighted block null denominators, and per-episode late nMSE for all three arms and five seeds. It runs the exact fixed-seed paired reducer and validates the same-seed joint guard. It is independent of encoder/model and optimization code.
- canary_e340.py and canary_e340.sbatch are prospective generated-only readiness. The launcher arguments are this source stage, its exact E340_STAGE.sha256 digest, the authenticated E337 parent stage, the authenticated E337 safe telemetry, and a fresh safe receipt path. Use only under separate authorized operational review. It compares exact native loss/steps/moments, strict-prefix parity, symmetric decisions, engagement, exhaustive counters and synchronized resource projections on one L4. It saves no checkpoint. This launcher has not been run.
- A matched fit array and complete feature-export coordinator remain pending physical readiness. Their integration must authenticate the passing canary, preserve the exact seeded support and engine, and use the independent reducer on the fixed development rows. Keep all historical held panels closed irrespective of the result.

The CPU suite checks 128 exact rational derivative coordinates with an independent forward-mode chain rule, Gram/direct norm agreement, swap symmetry, zero/cancellation/scale/effective-no-op counters, whole-group reducer agreement with an independently expanded bootstrap, and same-seed rejection. It does not substitute for checking the actual Torch/autograd path, L4 timing or fit convergence.
