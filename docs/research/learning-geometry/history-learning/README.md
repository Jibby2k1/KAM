# What does a repetition helper teach the decoder?

We trained a decoder with a small helper that estimates whether the next token will be new to the prefix. Then we removed the helper. [Additional Reuters stories](../history-geometry/wire.md) showed that the trained decoder kept an advantage over a position control. Does that mean it needed the correct history of each example to learn?

**The answer depends on how we read out the predictions.** On development abstracts the correct histories helped before calibration. After calibration, even a helper trained with shuffled histories retained most of the advantage over a decoder trained without a helper. These experiments probe a mechanism on previously opened data. They do not test the explanation on Reuters.

**The strongest simplification.** A helper with nine weights that always produce one constant shift matched the calibrated performance of the position-dependent mean within a prespecified margin. The same scalar function trained with one weight improved over baseline but did not meet that equivalence test. [See the optimizer explanation](#7-same-predictions-available-different-first-steps).

## How to read these experiments

Every experiment crosses dot and radial queries with hard targets (H) and transition smoothing (S). Each uses 16 paired starts and the same 128 development abstracts with 150 predictions each. For DR we fit temperature, then a correction to new-token odds based on history and the decoder's odds, separately for each model on another 128 abstracts. A suffix 0 indicates uncalibrated logits. A positive saving is the reference loss minus the candidate loss. The score files give natural log loss, perplexity, top-1 accuracy, reciprocal rank and Brier score.

The baseline B trains without a correction to its backbone. R trains jointly with a nine-parameter helper using prefix statistics. P uses nine position features. Each training head is removed before evaluation. Within-group loss measures how well the decoder selects the correct token when told whether it is new or familiar. A uniform change in odds between those groups cannot improve this measure.

## 1. When does the difference appear?

![Conditional savings over the original and position controls](onset.png)

We found lower within-group loss by the first saved checkpoint at step 128. The savings over position were 9.55–10.70 millinats per target then and 2.53–3.94 at step 512. All 32 comparisons passed. The first checkpoint limits how precisely we can date the change.

[Metrics](onset-scores.csv) · [Intervals](onset-tests.csv) · [Decision](onset-gate.csv)

## 2. Does the helper need the right row?

We shifted each training batch by a random nonzero row offset, preserving the entire history trajectory and its position distribution while leaving the decoder input, labels and novelty mask unchanged. This creates W. Across all four settings R saved 1.23–1.31 millinats against W before calibration. After DR the estimates fell to 0.09–0.14 and all four intervals included zero. W itself saved 3.62–6.27 over B after DR. A correct history matters for the raw output. We could not establish that it is necessary for the calibrated gain. This distinction does not prove equivalence.

![Shuffled versus aligned history comparisons](sham.png)

[Metrics](sham-scores.csv) · [Intervals](sham-tests.csv) · [Decisions](sham-gate.csv) · [Head weights](sham-weights.csv)

## 3. How can the parameters diverge if prediction scores are close?

![Near agreement on the first update and later divergence of the weights](paths.png)

The initial gradients differed substantially, but the gradient signs agreed. Adam's normalization nearly erased the magnitude difference on the first update. The weights later diverged. The two heads' median cosine similarity fell from 0.939 at step 128 to 0.815 at step 512. Parameter distance alone was a poor guide to calibrated performance here.

[Worked derivation, measurements and ten Lean proofs](first-step.md) · [Interact with the first update](https://www.raulv.dev/KAM/results.html#history-learning)

## 4. Does more training preserve the advantage?

We replayed the original first 512 updates and continued at the final learning rate of 0.0002 through step 1,024. Each model saw 4,915,200 target presentations, including repeats. This extends training on existing data.

![Conditional loss through 1,024 training steps](duration.png)

At 1,024 steps R saved 16.07–17.70 millinats of raw within-group loss over B and 1.71–3.07 over P. Seven of these eight tests passed. After calibration, total savings over P were only 0.23–1.52 millinats. Only the radial hard-label comparison passed against P, and three comparisons passed against B. The registered tests for consistent conditional gains, consistent calibrated gains and consistent shrinkage all failed. We cannot infer long-run convergence or a radial advantage from different significance decisions.

[Metrics](duration-scores.csv) · [Intervals](duration-tests.csv) · [Decisions](duration-gate.csv)

## 5. What if every text gets the same history at a given position?

M replaces the history features with their fixed training averages at each position. These are computed from both training streams before optimization and contain no information from the development split. The novelty mask still depends on the example. M removes the individual history features, not all access to the prefix.

![Aligned versus fixed features](average.png)

R beat M on uncalibrated total loss by 1.39–1.52 millinats per target in all settings. After DR, the difference shrank to 0.04–0.18 and none passed. M itself beat B after DR by 3.69–6.36 in every setting. Only two of the four M versus P tests passed. Feature rank and scale differ between these controls.

![Measured group residuals and head gradients over training](gradients.png)

The group derivative measures sensitivity to increasing all new-ID logits together. The head gradient weights these derivatives by the helper features. Both were measured along each model's own trajectory. The curves cannot establish which update caused a downstream gain.

[Metrics](average-scores.csv) · [Intervals](average-tests.csv) · [Decisions](average-gate.csv) · [Gradients](average-gradients.csv) · [Weights](average-weights.csv)

## Why nine parameters can behave like one

![Relative spectra and mean log-odds shifts at two checkpoints](geometry.png)

We evaluated the two deterministic feature matrices at all 150 positions. Both have nine independent columns numerically. Their singular spectra differ sharply. To quantify concentration, square each singular value, divide by their sum of squares and exponentiate the entropy of those shares. This gives 1.10 for mean history features and 8.70 for cosines. The comparison includes the constant and uses the original training units. It is sensitive to scaling and the chosen basis.

At step 512, an aligned head and a fixed-average head differed by a median **92% in coefficient distance**, yet only **11% in their average log-odds shifts**. Both distances divide the norm of the difference by the norm for M. We computed the shifts by multiplying each coefficient vector by the full training mean matrix. Linearity makes this the average effect on logits at each position. It removes all within-position variation. The medians use 64 query, start and objective combinations. The curves show means.

For M, a constant explains a median 99.70% of squared shift magnitude around zero. This is not variance explained around the mean. Projecting the learned M curve onto the cosine basis leaves only 9.17% of the centered curve's norm as error. The position model could approximate the mean profile, yet training produced a different shape. This weakens an explanation based only on representational capacity. These measurements alone cannot tell whether a single learned bias would yield the same predictions.

[All checkpoints](geometry.csv) · [Spectra](spectrum.csv)

## 6. When is training with the helper useful?

We cloned the backbone and its Adam moments at step 256. E used the helper only during the first 256 updates. L used it only during the second 256, starting from a zero helper with fresh moments. B never used it to update the backbone and R used it throughout. After removing the helpers we compared within-group loss and calibrated total loss separately.

The original learning rate sums were 0.41575 early and 0.14435 late. To control exposure we averaged each pair of rates 256 steps apart and used the same resulting 256-step schedule twice. The total stayed fixed. Data order, optimizer history and model maturity can still differ.

![Timing under the original schedule](timing.png)

![Timing under matched phase learning rates](balanced.png)

On the original schedule, E beat B on both measures in every setting. L beat E on raw conditional loss by 6.74–9.61 millinats per target, but the calibrated total comparison ranged from 0.48 in favor of L to 2.65 in favor of E. Neither phase won consistently on both measures.

Under matched rates L beat B on both measures everywhere. L also beat E by 12.29–14.51 on raw conditional loss. Its calibrated advantage over E passed only two of four comparisons. The original Mac check of the rates stopped on a difference of at most 2.17 × 10⁻¹⁹. Regenerating the formula independently in the Linux runtime matched every recorded rate exactly. Independent retraining from initialization at the first paired start reproduced the cloned runs.

Matching the rates increased the estimated late advantage in all eight comparisons, with seven passing the paired schedule test. We also asked whether using the helper throughout saved more than the separate early and late gains added together. This equals loss E plus loss L minus loss B minus loss R. Five of eight original and seven of eight matched effects passed. None of these secondary findings passed the requirement of eight out of eight. Continuing a trained head also carries its learned weights and optimizer history forward, so this cannot isolate a single cause.

[Original schedule scores](timing-scores.csv) · [Intervals](timing-tests.csv) · [Decisions](timing-gate.csv) · [Matched schedule scores](balanced-scores.csv) · [Intervals](balanced-tests.csv) · [Decisions](balanced-gate.csv) · [Paired interactions](phase-tests.csv)

## 7. Same predictions available, different first steps

An intercept I learns one number. A second helper C learns nine numbers and takes their dot product with a fixed vector of nonnegative constants. The constants are the mean of M over all positions. Neither helper sees the input through its features. Both still shift the set of IDs that are new to the current prefix.

**Same function class.** Each produces one scalar shift. Given a nonzero coordinate of the fixed vector, set the corresponding weight to the desired scalar divided by that coordinate and all other weights to zero. This realizes every intercept.

**Different optimization.** Let $g$ be the magnitude of the scalar gradient and $c_j$ the fixed input to weight $j$. All weights start at zero. The first Adam step in weight $j$ has magnitude proportional to $c_j g/(c_j g+\epsilon)$. Its contribution to the shift multiplies that by $c_j$ again. With zero epsilon and positive gradients the projected gain in units of learning rate is

$$
\sum_j c_j = 4.79544
$$

for this design, versus one for the scalar. With positive epsilon the loss of gain on each coordinate is $c_j\epsilon/(c_jg+\epsilon)$, bounded by $\epsilon/g$ for positive $g$. The zero-epsilon algebra treats a zero input as a zero contribution. The implemented optimizer uses positive epsilon. These identities concern the first update. Later moments and the changing decoder affect the trajectory.

[Five Lean theorems](Gain.lean) · [Axiom audit](Gain.log)

![The actual shapes and sizes of the shifts during training](bias-projection.png)

**C recovered the calibrated gain of M on these abstracts.** C saved 3.66–6.36 millinats per target against B. Its differences against M ranged from −0.024 to +0.032 millinats. All four adjusted intervals fell wholly inside the prespecified ±1 millinat equivalence margin. Both the baseline improvement and equivalence were required. The simple intercept I also beat B after calibration by 2.52–4.01 millinats but failed the equivalence rule against M. C led I after calibration in three of four adjusted tests. The raw C versus I comparison did not show that advantage.

These results concern training with a novelty mask. Even a constant shift still requires tracking which token IDs have occurred. All DR readouts also receive actual prefix statistics at evaluation.

[Metrics](bias-scores.csv) · [Intervals](bias-tests.csv) · [Equivalence flags](bias-gate.csv) · [Gradient statistics](bias-gradients.csv) · [Shifts](bias-projection.csv) · [Effect plot](bias.png)

### What happens beyond the first step?

With one scalar gradient sequence and a fixed positive feature vector, each helper coordinate receives the same gradient multiplied by its own feature. The first moments inherit that factor and the second moments inherit its square, at every step starting from zero. These statements allow any scalar gradient sequence. Bias correction uses the same time-dependent multiplier on each coordinate.

Write $m$ for the bias-corrected scalar first moment, $r$ for the square root of its corrected second moment, $y$ for the scalar log-odds shift and $d$ for AdamW's multiplicative decay. The projected update at learning rate $a$ becomes

$$
y_{t+1} = d y_t - a m \sum_j \frac{c_j}{r + \epsilon/c_j}.
$$

At zero epsilon with positive $r$, this is a scalar adaptive step multiplied by the sum of the features, with unchanged decay. At finite epsilon, each term has its own adjusted denominator. Simply multiplying the learning rate of a standard scalar AdamW optimizer also changes weight decay unless that is compensated.

[Seven more Lean results](Moments.lean) · [Axiom audit](Moments.log). These cover the moment recurrences, denominator identity and zero-epsilon projection under fixed positive features. The passage from the second moment to its positive square root and the full finite-epsilon recurrence above use ordinary algebra. The proof does not imply equal performance for two separately trained models.

We replayed C's recorded scalar gradient sequence in double precision. Across 64 training trajectories and four checkpoints each, the projected recurrence and nine-coordinate calculation differed by less than 4 × 10⁻¹⁵. The largest discrepancy against a recorded GPU shift was 1.23 × 10⁻⁶. This is a conditional replay of the gradients generated by C. It does not establish that independently trained scalar and vector models follow the same path. [Reconstruction errors](reconstruction.csv)


## 8. Does example-specific history help across genres?

We compared the same four trained systems on 256 previously examined windows each from news, books and bills, with 38,400 predictions per genre. Calibration used abstracts throughout. All four models had access to individual history features through DR at evaluation. The intervention changed the helper used during training.

![Savings from real histories relative to fixed means across three opened sources](meantransfer.png)

| Source | R savings over M, millinats | Passing comparisons | What the other controls show |
|---|---:|---:|---|
| Reuters news | 0.28–0.38 | 0/4 | M beat B and P in all four settings |
| Books | 0.68–1.06 | 4/4 | B had lower point loss than R in three settings |
| Bills | 0.22–0.86 | 2/4 | M beat B consistently, with mixed results against P |

On books the R advantage over M survived removing immediate repeats and restricting contributions to new IDs, retaining the original denominator. Better results against M do not establish improvement against the original model. The news windows here are distinct from the [114-story replication](../history-geometry/wire.md). This comparison resampled whole windows or archived bill clusters, required positive equal-cluster savings as well as the other criteria, and did not use a fresh holdout.

[All scores](meantransfer-scores.csv) · [Paired intervals](meantransfer-tests.csv) · [Decisions](meantransfer-gate.csv)

## How to audit these numbers

Each analysis paired the initialization and resampled whole abstracts, with 100,000 crossed draws. A positive decision required a lower bound above zero, at least 13 positive starts of 16 and a positive result after deleting each paper in turn. Negative decisions used the reversed conditions. Each tail used 0.025 divided by the number of comparisons within that analysis. Families were 32 for onset, 24 for the shuffle, 48 for longer training, 24 for fixed averages, 48 per timing schedule 24 for their secondary analysis, 56 for intercept controls and 84 for the genre comparison. These adjustments do not account for the entire sequence of exploratory work on these abstracts. A zero flag means unresolved.

Run [check_tables.py](check_tables.py) with Python 3 to reconstruct the 388 point estimates and check the decisions against the published intervals, signs and deletion summaries. Aggregate tables cannot reproduce the paired resampling without the individual predictions. The formal checks cover idealized algebra as specified in the [proof notes](first-step.md).
