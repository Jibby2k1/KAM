# Does the order of the first 128 updates have a lasting effect?

The 12 independent sampling units on the training side are complete initialization and shuffle bundles, indexed by 0 through 11 for seeds 52901–52912. Within each bundle retain all four prefix and suffix combinations and both scorers together. Keep the same physical head indices across these fits. No sorting or post hoc matching. The original 1,024 PNNL reports have equal weight, with 150 targets each. The eight development windows are fixed. Remote attention is the fraction outside the three most recent available positions. A suppression cost is the increase over clean prediction in calibrated negative log likelihood (nats per target) or natural log rank. A larger cost signals more dependence on remote access under this intervention.

## Quantities per bundle, scorer and layer

For a final three-head vector subtract its head mean. Call the resulting vector Xpq for prefix p and suffix q, each in {0,1}. For costs the target is the mean vector over reports. For remote attention use the fixed development probe. Compute

    Pq = X1q − X0q                  Qp = Xp1 − Xp0
    early = (‖P0‖² + ‖P1‖²)/6       late = (‖Q0‖² + ‖Q1‖²)/6
    gap = early − late.

Each quantity is a mean squared change per head, averaged over both matched settings of the opposite factor. The raw values are in squared units. This measures order sensitivity of relative head roles. Head-independent shifts have no effect. The interaction contributes equally to both energies and cancels from their difference. Expanding the squares gives the efficient identity

    gap = (X10 − X01) · (X11 − X00) / 3.

Let H be the corresponding centered **remote attention** prefix difference at update 128, prefix 1 minus 0. Require exact agreement between suffixes through that checkpoint. For each final metric compute the secondary alignment H · (P0 + P1)/2. This is an unnormalized dot product across all three heads. Positive alignment means the same prefix change tended to raise early remote mass and the final metric in the same relative directions. Zero vectors stay in the sample. Alignment mixes magnitude and orientation. Only remote attention is observed at 128 for this test.

## Handling report noise

Squaring a measured mean rewards variability across reports. For each cost edge, form its centered difference dᵢ separately for every paired report i. With N = 1,024 estimate its squared mean norm by the mean off-diagonal product

    U = (‖Σᵢ dᵢ‖² − Σᵢ ‖dᵢ‖²) / (N(N−1)).

This is unbiased for the squared population mean under independent, identically distributed reports conditional on the fit. It may be negative. Retain the sign. Also report plug-in squared means as a descriptive comparison. The correction applies to the two cost metrics only. The fixed development probe defines a finite estimand. The alignment uses report means linearly.

## Paired uncertainty and decision

Use PCG64(52377) for 50,000 draws. First draw all 12-column bundle indices, then all 1,024-column report indices, row-major int64 with replacement. In each draw use the Cartesian product and the same indices for every condition. Recompute cost energies excluding equal draw slots. Repeated report identities in distinct slots remain. Since the conditional expectation of this resampled U is the original plug-in V, recenter each bundle’s resampled cost gap by adding its original U-gap minus V-gap before averaging the sampled bundles. This corrects the bootstrap location. No such correction enters the linear alignment or fixed probe.

Average bundles equally. Use linear percentile endpoints 0.025/24 and 1−0.025/24 for a joint Bonferroni family of gap and alignment × three metrics × two layers × two scorers. A positive test requires a positive estimate and adjusted lower endpoint strictly above zero. Reverse signs and use the upper endpoint for negative. Otherwise unresolved. Counts of agreeing bundles are descriptive.

**Primary success** requires positive layer-two gaps for both remote fraction and NLL in both dot and radial. Apply the same conjunction separately for secondary alignment. Log rank and layer one are secondary checks. No secondary test can rescue primary failure. No choice of a better order or scorer follows from the result.

Percentile limits are approximate with only 12 bundles and can be unreliable near a degenerate zero signal. Correlation among reports can affect both noise correction and uncertainty. New shuffles on opened PNNL data test schedule sensitivity conditional on the corpus and probe. They cannot establish source transfer, isolate optimizer effects, or compare per-update efficiency across periods of different lengths.

Run `python -B infer.py` to write `tests.csv`, `starts.csv` and `heads.csv`. Then run `python -B decision.py`. Both scripts accept `--self-test` without outcomes.
