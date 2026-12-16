# Independent HAR70+ prediction audit

All loss contrasts and declared decisions reproduced. The CPU replay checked 2,496 participant summaries covering all 13 arms, three starts, 16 held people, two views and two score treatments. It used every evaluation prefix. No extra models were trained.

## Independent calculation

The input audit checked exact source recovery and the strict overlap mask. The scorer rebuilt positions 9, 16, 24, 32, 40, 48, 56 and 64 by direct indexing into each 65-symbol window, with nine prior symbols at their original positions. We loaded the update-128 weights without importing the study's attention, data, calibration or scoring functions. PyTorch functional layers and causal scaled dot-product attention on CPU reconstructed the network. An appended coordinate implements the radial score correction. Each split learner's two normalized streams produced separate logits which were averaged. The bigram counted only the eight selected transitions from each calibration window, adding half a count to each candidate next symbol.

Each network fit one shared scale and 16 offsets on 11,312 calibration targets from two disjoint people with equal person weights and a 0.00001 squared-offset penalty. Independent double-precision L-BFGS solutions were inside the allowed multiplier range, with maximum absolute gradients below 0.000001. Both views used those same fits. The primary view retained 89,584 held predictions per start and the stricter overlap screen 82,888.

## Agreement

- Maximum per-person NLL difference was below 0.00000010 nats. Bigram error stayed below 0.000000000001 nats.
- Teacher divergence differed by less than 0.000000064 nats and the fitted multiplier by less than 0.00000031.
- Every calibrated top-one count matched. The raw label-trained split model at start 3511 had one extra correct CPU prediction in each view. The affected participant's CPU scores had one exact tie for first place. The largest resulting change in participant accuracy was under 0.020 percentage points. Aggregate records cannot identify the exact differing GPU row.
- A separate script recomputed all 274 metric summaries and all 130 contrasts across the new and earlier panels. Reproducing the 50,000 paired draws as participant frequencies and directly interpolating sorted quantiles confirmed the intervals, seed signs, estimands and decisions.

## Scope

A negative value for pair minus intact loss favors pairing. Pair averaging excludes the true class, so it preserves the teacher's probability for the sole other symbol in that class's pair exactly. The test imposed a one-sided noninferiority bound. It does not establish equivalence or show that all within-pair distinctions can be removed. The intact student did not beat borrowed rankings. The calibration bigram outperformed the intact and pair students in both views. Three thresholds coincided at zero and two symbol IDs were absent. Both discretization and calibration are sensor specific. The paired intervals condition on those two calibration participants and the three fits. This is an audit of evaluation and summary arithmetic, without independent training replay.
