# E438 · Generated-only optimizer check

The literal lifted selector failed to replay direct coefficients even with passing SVD/right-inverse checks. Worst direct-versus-literal output drift remained 0.45191 in FP32 and 0.14829 in FP64 after correcting the pre-step coefficient snapshot. The original v1 source and negative report are preserved. The exact identity selector control, which still applies a dense selector before key scoring, agrees exactly with direct logits, beta, gradients and both stored AdamW moments on all generated lanes.

In FP32 the numerical `QQ⁺` off-diagonal maxima are 7.52e−8–2.02e−7. At the first batch, rows absent from the input have zero direct and exact-selector gradients, while the literal absent-row gradient maxima are 5.50–11.88 AdamW epsilons. The maximum absolute first update to an absent-row coefficient is 0.00846–0.00922. All five FP32 seeds breach the registered 3e−5 logit bound at step two. In FP64 the first update is about 1e−9, yet four of five seeds breach the bound at pre-update step four. The initial displaced coordinates agree with the zero-state AdamW formula. This is a generated observation of a concrete leakage path. Later growth may depend on the optimizer state and effective coefficient regularizer.

The safe outputs from this generated run include row gradients of generated data only. No native model state, role, or outcome appears. The runtime is arm64 Torch 2.10.0 on CPU. For a different runtime, the expected interpretation follows the tests and observed outputs on that runtime, not equality to these exact stored floating numbers.

```sh
shasum -a 256 -c PHASE_B_GENERATED.sha256
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3.11 -B optimizer_geometry_e438.py --device cpu
```

The script treats the preservation of literal lift failure as a scientific result, and returns nonzero only if the extra exact-selector control fails or an invariant breaks. Full native fitting and release remain separate. The literal lifted parameter path does not qualify as a native equivalence comparator from this work.
