# When sharpening helps a binary forecast

**For a fully flexible population predictor, the Gaussian auxiliary can improve probability estimates without learning a single new ordering.** It preserves every pairwise ranking, keeps the most likely class, and makes noncentral probabilities more extreme. This hurts expected log loss on clean labels. With 20% symmetric flips, it partially repairs the damage at every interior truth except a tie. The same guarantee holds for all flip rates from 5% to below 50%.

![A 75% true rate and a changing flip rate](calibration.svg)

At a true 75%, clean training yields 75.747% and costs 0.151 millinats per label. With 20% flips, the observed 65% becomes 65.714% and saves 3.040 millinats against the uncorrected forecast. The examples use population calculations, with no fitted reader or evaluation data.

## What Lean verified

Let $q$ be the observed Bernoulli rate, $p$ the free forecast, and $r$ the true rate, all strictly between zero and one. Write $C_q(p)=-q\log p-(1-q)\log(1-p)$ and $k(t)=\exp(-2t^2)$. We minimize the binary objective

$$
L_q(p)=C_q(p)+\tfrac1{10}[1-(1-q)k(p)-qk(1-p)].
$$

1. **Unique optimum.** Define $a(p)=p^2(1-p)k(p)$. The rescaled derivative $G_q(p)=p(1-p)L_q'(p)=p-q+\tfrac25[(1-q)a(p)-qa(1-p)]$ extends to the endpoints with values $-q,1-q$. The bound $a'\ge-2$ on the unit interval gives $G'_q\ge1/5$. There is one root $p_*(q)$. Comparing derivatives on each side using $p(1-p)\le1/4$ yields the global bound $L_q(x)-L_q(p_*)\ge\tfrac25(x-p_*)^2$.
2. **Confidence and ranking.** At $p=q$, the sign of $G_q(q)$ equals the sign of $k(q)-k(1-q)$. Thus the optimum moves away from one half except at a tie, increasing clean log loss strictly. At fixed $p$, the score decreases strictly with $q$. Hence $p_*$ is strictly increasing across inputs. Its center slope is $1+\exp(-1/2)/10$, about 1.06065. With flip rate $\eta$ the slope relative to truth is multiplied by $1-2\eta$, giving 0.63639 at 20% noise.
3. **Partial repair.** For $q=\eta+(1-2\eta)r$ and $r>1/2$, $G_r(r)\ge -(2r-1)/20$ follows from $k(1-r)-k(r)\le4r-2$. Shifting from $r$ to $q$ adds $\eta(2r-1)D(r)$, where $D(p)=1+\tfrac25[a(p)+a(1-p)]>1$. For $1/20\le\eta<1/2$, the root therefore satisfies $q<p_*(q)<r$. Reflection gives $r<p_*(q)<q$ below one half. Both imply $C_r(r)<C_r(p_*(q))<C_r(q)$. A tie stays a tie.
4. **Exact recovery and the low-noise caveat.** The inverse map is $b(p)=G_0(p)/D(p)$. For a fixed noncentral truth the unique flip rate yielding the exact truth is
   $$
     \eta_{\rm hit}(r)=\frac{r-b(r)}{2r-1}\in(0,1/20).
   $$
   Below this rate the forecast overshoots truth. Above it and below 50% it undershoots. By continuity, sufficiently small positive noise still hurts log loss for every fixed noncentral truth. The exact-recovery threshold and the break-even comparison answer different questions. For $r=0.75$, bisection estimates break-even near 0.755% flips and exact recovery at 1.516%. Only the exact-recovery formula is formally certified. The 5% sufficient condition need not be tight.

## What this lets us claim

The auxiliary supplies a specific confidence transformation. In this ideal binary setting a post hoc application of the same map can reproduce the optimum from the observed rate. A scalar temperature can approximate it near a tie. The analysis supplies no guarantee for a shared logistic reader, other coefficients or widths, asymmetric noise, finite optimization, or retrieval quality. An empirical gain beyond a matched calibration control would need separate evidence.

## From the theorem to an actual reader

**Correntropy improved the raw forecasts under noisy supervision on all three sources. After the two readers had the same opportunity to calibrate on separate clean data, no source cleared the one-millinat benefit rule.** In this small experiment, correcting confidence is a sufficient explanation for most of the improvement. It is still possible that the objectives prefer slightly different directions.

![Noisy training results before and after calibration](calibrated.svg)

## From a question to a probability

When a token repeats in a prefix, should we copy the token that followed its previous appearance? A logistic reader saw eleven local and frequency cues, including the chance that two successor votes agree. It was given the earlier occurrence. The selection rules below keep misses. We measured 1,728 eligible positions on Web, 459 on Godot and 560 on OpenTelemetry. Test labels were clean. These are previously examined sources.

The two objectives were ordinary binary cross-entropy and the same loss plus a Gaussian correntropy auxiliary. Six common training masks each flipped labels with probability 20%. A third reader knew the corruption rate. We separated all 16,309 fitting opportunities from 3,021 calibration opportunities by source group, document and host. Each model fitted its own positive multiplier by minimizing log loss on calibration alone. No fitting used the three evaluation sources. Stages and settings were frozen before scoring.

| Savings from adding correntropy per noisy-fit decision | Raw | Independently calibrated | Calibrated positive masks |
|---|---:|---:|---:|
| Web | +2.959 [2.085, 3.785] | −0.009 [−0.178, 0.164] | 2/6 |
| Godot | +2.097 [0.343, 3.722] | −0.303 [−0.641, 0.019] | 0/6 |
| OpenTelemetry | +4.388 [2.976, 5.658] | +0.218 [−0.050, 0.493] | 6/6 |

Values are millinats per decision. Positive favors correntropy. Adjusted 95% intervals use 50,000 paired whole-host or publication-day draws, conditional on fits and adjusting for 24 contrasts. In the calibrated comparison, all three upper bounds fall below one. On clean training the calibrated difference was +0.051, −0.482 and +0.477 millinats respectively. The last passed a positive lower bound. Only the raw OpenTelemetry comparison met the full noisy gain and clean safety rule. The [known-channel control](decisions.csv) did not establish an additional consistent benefit.

A separate formal result above explains why this can happen for a free Bernoulli forecast. Sharpening can improve noisy probabilities while preserving every ranking. The shared logistic model can change ranks. Against ordinary training, its noisy-fit mean number of changed classifications on Web was three out of 1,728. The raw appearance of robustness does not identify a new representation.

## Supplied lookup on ordinary text

| Dot decoder | All targets | Native perplexity | Fixed copy rate | Learned CE probability | Learned over fixed, millinats per full target |
|---|---:|---:|---:|---:|---:|
| Web | 98,304 | 63.436 | 60.953 | 60.793 | +2.629 [2.016, 3.241] |
| Godot | 32,000 | 62.282 | 60.192 | 60.090 | +1.688 [0.794, 2.605] |
| OpenTelemetry | 26,624 | 73.931 | 69.902 | 69.605 | +4.264 [2.939, 5.616] |

The [secondary intervals](language_ci.csv) use all groups and adjust for six comparisons. The candidate receives the chosen probability and the remaining vocabulary retains its original conditional distribution. Changes in log loss between gates therefore coincide for both backbones. The same conditional odds calculation was verified against full vocabulary changes. The match was provided in this experiment.

## Reproduce the calculation

[Interactive lesson](https://www.raulv.dev/KAM/confidence.html) · [Lean source](Calibration.lean) · [Numerical check](check.py) · [Full binary scores](readers.csv) · [Paired contrasts](contrasts.csv) · [Temperature fits](calibration.csv) · [Learning curves](steps.csv) · [Language scores](language.csv)

In a Mathlib v4.23.0 project with Lean 4.23.0, run `LEAN_BIN=lean lake env bash /path/to/calibration/proof.sh`. The audit compares the declared theorem names against 56 axiom reports and treats warnings as errors. Only the standard axioms of propositional extensionality, classical choice and quotients occurred. Run `python3 check.py` for the independent numerical calculation. The optional `--svg` argument writes the theoretical curve in the current directory. The proof concerns a free probability per input. All language measurements below and above are separate empirical observations.

## Selection and measurement

Use the same 2,046-token vocabulary and 65-token windows as the [attention study](../attention-shape/splines.md). At each zero-based query index from 16 through 63 the token must be alphanumeric, with exactly one previous occurrence at least five positions away. That earlier token’s successor must be a different alphanumeric token. It is the supplied candidate. Eligibility stops at the query. Count a success when the next token is that candidate. The held samples included 835, 220 and 294 successes in table order.

The eleven inputs were log-one-plus lag and position, byte lengths of the cue and candidate, two word-boundary flags, a shared predecessor flag, log-one-plus counts of cue, candidate and pair, and the sum of squared successor frequencies given the cue. Counts used fitting windows only, excluding each fitting example’s entire host from its own counts. Standardization used only fitting examples. We held a full source group apart for calibration. No documents, hosts or contiguous 32-token spans were shared among fitting, calibration and held Web windows.

Each of 21 logistic fits started at zero with an unpenalized intercept. We ran 160 full-batch Adam steps at 0.05 with moments 0.9 and 0.999, epsilon 1e−8 and a penalty of 0.0005 times squared slopes. The third control passed its forecast through the known binary noise channel before computing training cross-entropy. At evaluation it reported the pre-channel forecast. Clean fits used unmodified labels. Corrupted fits used six NumPy default generators seeded 2301 to 2306. Positive calibration scales minimized cross-entropy on clean calibration examples in the interval [0.05, 8]. No held outcome determined the scale.

The rule required a mean gain of at least one millinat on noisy fits with positive adjusted lower bound, positive signs on five of six masks, positive gain after any single group deletion, and clean lower bound above −1. We resampled 366 host groups on Web and 124 and 100 eligible dates on the two publishers. The language comparison used 384 hosts and 138 and 108 dates. Results condition on those sources and the fitted models. The release includes aggregate measurements. Source texts and trained models are separate from this mathematical demonstration.

The objective is inspired by [Liu, Pokharel and Príncipe on correntropy](https://doi.org/10.1109/TSP.2007.896065). The particular coefficient, proof and experiments here belong to this study.
