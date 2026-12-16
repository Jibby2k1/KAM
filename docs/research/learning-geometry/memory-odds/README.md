# Why a repeated phrase deserves different bonuses

Suppose a phrase occurred twice before and one continuation was "blue". The local memory assigns blue probability q = 0.5. A decoder might already predict blue with probability p = 0.5, or might give it just 0.01. Mixing decoder and memory equally leaves the first forecast unchanged but lifts the second to 0.255. A score based solely on how many times blue appeared misses a distinction the probability mixture uses.

![Fitted curves, decoder probability and held-out perplexity](credit.png)

## The calculation

For each candidate i let pᵢ be the decoder probability. Find every earlier occurrence of the latest two tokens with a continuation already observed. Divide each candidate's continuation count by the total to get qᵢ. With no match, retain p. Otherwise add the following bonus to each logit and normalize over all 2,046 symbols.

    bonus = ln(1 + t qᵢ / pᵢᵍ)

Here t is a positive scale calibrated separately in each condition. At g = 0 the bonus depends only on the candidate's share of past continuations. At g = 1 exponentiating the corrected score gives unnormalized mass pᵢ + t qᵢ when starting from log probabilities. The sum is 1 + t. This is exactly a probability cache with mixture weight t/(1+t). Matching that unnormalized mass forces the multiplier 1 + t qᵢ / pᵢ when pᵢ is positive. Two candidates with the same positive memory probability but different decoder probabilities cannot both use the same multiplier to achieve that mass. This algebra does not claim optimality for a cache.

[Lean checks](Odds.lean) cover unnormalized mass, the normalized scalar mixture identity, the forced multiplier and the two-candidate obstruction. [Lean 4.23 axiom audit](proof.log). The probability cache is a baseline. We claim no novelty for mixing probabilities.

## First test · can a learned curve beat a fixed rule?

| Frozen decoder plus memory | Python stdlib | PyTorch |
|---|---:|---:|
| No memory |152.45|167.72|
| Logarithmic count |100.34|98.70|
| Separate weights for first and later matches |96.88|93.62|
| Monotone spline |96.60|93.36|
| Probability cache |**90.60**|**85.27**|

Perplexity is the exponential of mean next-token loss across three paired fits. Lower is better. A nonnegative piecewise linear spline on counts with knots at 0, 1, 2, 4, 8, 16, 32 and 64 beat a scaled log(1 + count) by 38.03 [30.45, 45.70] and 55.60 [50.54, 60.61] millinats per target. On non-whitespace targets it saved 46.25 and 59.91. The spline failed the minimum gain per start against two scales and lost to the probability cache on both libraries. [First test](memory.csv) · [Decisions](decisions.csv) · [Calibration](fit.log).

## Follow-up · what does the decoder probability contribute?

| Memory rule | NumPy | SymPy |
|---|---:|---:|
| No memory |177.24|213.15|
| Count spline |90.55|104.36|
| g = 0 |98.64|109.01|
| g = 0.5 |89.23|99.40|
| g = 1 |**83.59**|**93.81**|
| Learned trust using counts and decoder support |82.46|93.53|

Among the three fixed exponents, g = 1 saved 165.60 [82.81, 280.04] and 150.22 [133.39, 168.32] millinats per token against g = 0. Against g = 0.5, savings were 65.30 [29.35, 114.59] and 57.89 [50.80, 65.54]. All four comparisons passed. The fixed mixture assigned about 49% to memory when a match existed. Removing whitespace targets from scoring still gave g = 1 perplexities of 359.10 and 523.49 versus 441.62 and 608.40 at g = 0. These scores describe only the retained targets and should not be compared with full perplexities.

A secondary fit allowing g to vary on [0,2] chose 1.035, 1.210 and 0.992. None hit a bound. A logistic gate conditioned on total matches, distinct continuations and the decoder's probability mass on those continuations improved both point estimates slightly. It failed all eight advancement tests against the fixed weight, count-only control, shifted-feature sham and fixed weight on non-whitespace targets. The sham rotates only the support feature across rows at the same position. On SymPy non-whitespace, adaptive trust cost 10.48 [6.71, 14.10] millinats against fixed. [Follow-up scores](odds_scores.csv) · [Comparisons](odds_tests.csv) · [Fitted coefficients](odds.log).

## Scope and audit

The frozen models are three small dot decoders, each with 261,246 parameters, two blocks, three heads and width 48. Each trained for one pass over 16,384 Web windows, 64 targets per window (1,048,576 targets), in 256 AdamW updates at .002. Full causal context was available inside each window. We calibrated memory after training on 2,236 disjoint 65-token windows from Web and six other documentation sources (C4, FineWeb-Edu, Matplotlib, Pillow, PyQtGraph, NetworkX, Tornado and Bokeh). Memory resets per window. This measures a change in the prediction rule at inference. It does not show better pretraining or a KAM advantage.

Each evaluation window is the beginning of the first eligible docstring in a file, keeping original indentation. We excluded tests and exact 32-token matches with the training, calibration, previously scored panels or earlier accepted windows. We evaluated 457 standard-library files, 1,115 PyTorch files, 107 NumPy files and 578 SymPy files, 64 targets each. Related files can still share patterns. This is a narrow test of documentation, with large formatting effects. These frozen checkpoints differ from the jointly trained [earlier count pilot](../neural-counts/README.md).

We used 20,000 paired file bootstrap draws conditional on three fits, with familywise 95% Bonferroni intervals over eight and twelve contrasts respectively. Advancement required positive lower bounds and at least .002 nats saved per token in each start. The intervals do not capture uncertainty across future libraries. A separate CPU replay using explicit candidate counts on 24 high-repeat windows per calibration or follow-up panel matched sparse losses within 0.000003 nats. [Audit](audit.log) · [Reference calculation](reference.py). This aggregate release excludes checkpoints and source text.
