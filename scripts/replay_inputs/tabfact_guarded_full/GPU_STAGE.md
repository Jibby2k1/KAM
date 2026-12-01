# E162 guarded full TabFact GPU handoff

Use the private `gpu-stage-v1` directory as an exact stage. It contains only the new label-free held token wire, immutable source/commissioning commitments, the inherited E155 evaluator and this runner. The original protocol, geometry and calibration files remain in their prior directories. This stage does not contain the previous E155 held panel, labels, or logits.

```sh
cd "$REMOTE_PRIVATE_STAGE"
sha256sum -c SOURCES.sha256
sbatch guarded_full.sbatch "$REMOTE_PRIVATE_STAGE" "$REGISTERED_LLAMA"
```

The source check excludes the private held bytes. The runner verifies the original E155 model/causal-mask/cache fixture on the device first. It then verifies and deserializes the exact new 48-table wire. Every table keeps its native B4/B2 groups. The guard uses radius 0.375 from the fixed 35-of-73 in-sample commissioning decision. A pooled margin at the boundary forces full fallback for its whole original group. All three routes return pooled scores inside the timer. Cross-route fidelity checks occur after synchronized timing and incremental memory capture. No per-view scores are written to disk. The output includes the fixed-cohort uncertainty and mismatch counts, group skip fraction, original GPU fixture and source commitments.

The local CPU test used a fake reader and actual binary32 margin bits. It checked whole B4 fallback, accepted B2, unchanged inputs, preserved ties, separate exact fallback-vs-full bits, and balanced timing order. Shape-only source validation checked 48 tables, 790 views, and 203 groups. Real numerical fidelity, gate outcome and latency remain unmeasured in staging.

```sh
python -B runner.py --fixture
python -B runner.py --verify-blind-geometry
```
