# E588 exact nonnegative dose ceiling on frozen ConditionalQA scores

E581 compared the original transported score arrays at their registered dose of one. E588 asks an owner-label-conditioned capacity question on the same 401 project-held pairs. What is the greatest number of strict directional or raw-reversal wins reached anywhere along each archived affine score line from the original zero-residual array? The direction and raw endpoints each have their own maximum.

## Exact calculation

Read binary64 words as exact dyadic rationals. For each pair, use a shared power-of-two denominator to obtain integral intercepts and slopes. Let $a$ and $b$ range across opposite exclusive support ordinals. The raw metric requires both ordered margins strictly positive in every comparison:

$$
s_{\mathrm{left}}(a)-s_{\mathrm{left}}(b)>0,\qquad
s_{\mathrm{right}}(b)-s_{\mathrm{right}}(a)>0.
$$

The directional metric requires the sum of these margins strictly positive in every comparison. This is equivalent to a strict positive E581 query-difference gap. Constant failures empty the pair's interval. Every positive crossing is open, and an interval contains zero only if all constraints already pass strictly at zero.

Between crossings the whole-panel count is constant. At a grouped positive crossing first subtract the intervals that end there. This gives the count at the crossing exactly. Then add the intervals that start there to get the count in the following open cell. Include zero and the unbounded tail. The result is a global finite count, not a numerical grid estimate. An independent exact interpolation at an internal rational witness checks the returned maximum. The receipt reveals neither that witness nor any crossing coordinate. It reports fixed doses and separate shrinkage and extrapolation ceilings.

E477 already checks the per-pair affine intersections and fixed top-k comparisons. E352's half-open endpoint sweep and E056's complementary half-open confidence sweep have different equality rules. E588 reuses the underlying interval argument and independently tests the strict unbounded sweep in Python. It adds no Lean proof count. A raw strict result implies directional correctness on the same dose. A directional result alone gives no raw reversal or complete evidence claim.

## Scope

The same owner-pinned E581 source role, completed grade, blind score seal and key mappings are required. Archive endpoints at zero and one are replayed from their exact score words, including strict/opposite sign and bottleneck tie status. The +5-point comparison against the original fixed ordinary and swapped direction baselines is an *inclusive point arithmetic* check on the retrospective count. It does not alter the earlier practical null or its intervals. A strong retrospective ceiling still gives no prediction for another roster and is not a fit or recommendation. The mathematical interpolants may differ from a fresh floating implementation of a model-weight scaling.

## Replay

Use Python 3.11 or newer with NumPy and the unchanged E580/E581 source dependencies. The generated fixture uses no actual E581 artifacts. It independently enumerates all affine crossover cells using Fraction, checks a shared strict endpoint, exact signed zero, an unbounded interval whose threshold exceeds binary64, and nonadjacent paired-score views with the original grader.

    ./check.sh /absolute/E580_E581/source python3.11

For an authorized owner run only, keep the original held rank and grade config where they already live. Use canonical paths, a fresh output directory and its private parent. Hash verification precedes any owner-key read.

    python3.11 -B owner_e588.py --stage-sha256 E588_STAGE_MANIFEST_SHA \
      --e581-stage /absolute/E580_E581/source \
      --completed-e581-aggregate /absolute/original-E581-held-grade/aggregate.safe.json \
      --existing-held-grade-config /absolute/original-held-grade-config.private.json \
      --output /absolute/fresh-private-parent/e588-result

The program prints the digest of its own aggregate. The original E581 completed grade is pinned to 7dfdbd16f8ca4f8eecbb862a6117ffc150380022715f047821b52a466724f740 and the blind rank to 39e92c77bb12bf59cb176fc31b6d24dcc3973b54d5c3066db1474984b4081e53. No new model, training, held scoring or artifact transfer is part of this package.
