# E386 generated paired-state reducer

Run with Python 3.11 and the two sealed stage-v2 L4 terminal exports. Supply independently obtained SHA-256 digests for those exact files.

```sh
shasum -a 256 -c E386_REDUCER.sha256
python3.11 reduce_e386.py \
  --k4-terminal /owner/k4/terminal.safe.json --k4-sha256 K4_DIGEST \
  --t1-terminal /owner/t1/terminal.safe.json --t1-sha256 T1_DIGEST \
  --output /owner/e386/new-aggregate.safe.json
```

The command checks both terminal digests before reduction and creates the output only after all checks pass. It reports the aggregate digest. The terminal files must attest the exact protocol, corrected stage-v2, generated-only prior canaries, five fixed seeds, 40 completed stock and optimizer replays per architecture, shared probe and matched seed tape commits, and the pinned L4 resource envelope. Counts and rounded geometry must agree with the terminal rows. A malformed or numerically invalid receipt stops the reduction.

The estimator uses each architecture's complete four-arm eligible states, weights the five existing seeds equally, and resamples whole states with replacement within each seed. All arm comparisons use the same draws. A fixed Python stdlib `Random(386271)` starts anew per architecture and generates 4,096 draws. The two dual-improvement differences have linearly interpolated 2.5th and 97.5th percentile limits, and each needs a point difference of at least +0.10, a strictly positive lower limit, and at least four positive seed differences. The one-sided 95th percentile of projected minus stock fresh late nMSE must be at most +0.0002. When a seed has zero eligible states the equal-five-seed estimand is unavailable. Eligibility requires 12 of 40 states and at least two from every seed for each architecture.

Counts of actual current-update descent directions and fresh joint factor improvement use separate fields. Per-seed entries are summaries only. The output contains no sample indices, raw arrays, weights, training episodes, benchmark items or model performance outside the generated probe. A local one-step effect supports no conclusion about subsequent training or generalization.

Run the independent generated receipt replay from the package directory.

```sh
python3.11 fixture_reduce_e386.py --output new-generated-check.safe.json
cmp E386_REDUCER_GENERATED.safe.json new-generated-check.safe.json
```
