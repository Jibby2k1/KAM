# E337 · Read-only two-factor diagnostic runner

This stage contains the original E337 prospective protocol and a separate implementation lock. It copies exactly the required E320 source and the pinned E290 source engine. The runner verifies both inherited manifests and calls the original E320 canary, complete fit terminal and checkpoint verification logic. It does not expose a held-phase command. Both supplied E320 legacy artifacts are development-side. Predeclared geometry enumerates the integer source alphabet; it never emits a held-role tape. The independent canary has no external model or legacy run arguments.

## Local generated validation

~~~sh
shasum -a 256 -c E337_STAGE.sha256
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3.11 -B fixture_e337.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3.11 -B fixture_runner_e337.py
~~~

The first fixture uses exact rational arithmetic and an independent capacity enumeration. The second uses newly constructed CPU models at independent fixed seeds, then, in a temporary directory, verifies archive-style file and tensor binding using the original E320 loader. It rejects an altered stored output, balanced-support value, or tensor pin. Both generated architectures preserve raw tensor bits, check the zero-scalar influence guard and three readout surfaces, and run all 4,096 draws through a constant-effect paired bootstrap control. The CPU admission is deliberately insufficient for replay on HPG.

## Owner-only physical admission

Use a fresh owner output path on one UF DSI L4 and only after the source stage digest is independently verified. Use the inherited exact deterministic FP32 CUDA stack and no Bala allocation.

~~~sh
sbatch "$STAGE/e337_l4.sbatch" "$STAGE" "$STAGE_PIN" canary --output "$PHYSICAL"
~~~

The canary measures both actual model architectures on independent generated source and freshly initialized tensors, in fixed 12×24 carrier batches. It simulates the original exact 384-episode audit, the original 288-observation balance audit and the new 4,608-observation feature/CPU reduction. It warms and then times two repeats per architecture. Admission requires positive clocks, unchanged generated weights and endpoint values, identical observation-hook output and at most 480 projected seconds. The projection uses 120 exact snapshots, 1.4 times the largest measured per-architecture sum of warmed operations plus explicit per-snapshot and fixed allowances. Both peak allocation and reserve must be at most 4 GiB. The separate owner replay has a 600 s application ceiling and a 12-minute physical wall, with one device on the same verified runtime.

## Owner-only development replay

Run only with approved owner-side read-only E320 development checkpoint access and a positive exact E337 physical canary commitment. The E337 stage accepts no raw source input or held artifact. Use the same immutable E320 canary and development aggregate that accompanied the original 30 fits.

~~~sh
sbatch "$STAGE/e337_l4.sbatch" "$STAGE" "$STAGE_PIN" replay \
  --e320-canary "$E320_CANARY" --e320-development "$E320_DEVELOPMENT" \
  --fits "$E320_FITS" --physical-canary "$PHYSICAL/generated-physical-admission.safe.json" \
  --physical-canary-sha256 "$PHYSICAL_PIN" --owner-development-read-only-authorized \
  --output "$NEW_TELEMETRY"
~~~

First verify all thirty cell/terminal records and 120 original file/tensor identities. Reconstruct the original full development seal by the inherited E320 verifier. Next reproduce the exact archived original 384-episode development scores for all 120 snapshots, including direct coordinate error and the adapted/prior-only window values. Independently reproduce each original fixed 288-row support score within the registered 5e−6 absolute limit. A failure aborts the study before construction of the new owner-side assessment panel. Only after the complete readback pass does the runner build the two new disjoint development-only ray roles and collect readouts. The fixed physical batch of 288 observations pads the last batch of each role with repetitions of its first tail row, and removes all fillers before calculation. The head hook observes the 32-dimensional final norm output, the raw four-dimensional affine projection and the original width-four normalization/readout. The runner verifies reconstruction and checks a native no-hook repeat against the hooked normalized bits.

The output `development-telemetry.safe.json` contains aggregate family moments, matching and other-coordinate covariance, complete Walsh energy and the four fixed calibration contrasts with disjoint-group conditional intervals. Calibration-estimated whitening applied to the assessment covariance gives spectral diagnostics, which need not be in the unit interval. It does not estimate the population canonical correlation. The reducer keeps row-level tensors and probes in memory, writes no original/new source rows or checkpoint payloads, and has no permission to reconsider the closed E320 release. Tests and prior source hashes are stage-level inputs. Hardware admission and owner-side replay remain pending.
