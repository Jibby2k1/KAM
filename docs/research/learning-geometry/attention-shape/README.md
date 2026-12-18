# Can a bend in attention help prediction?

[Follow-up · What can two bends do together?](splines.md) · [Interactive lesson](https://www.raulv.dev/KAM/attention-splines.html)

A head can preserve its most likely key while changing how much each key contributes. We tested whether that extra freedom helps a small decoder predict technical writing. **Plain dot attention kept the lowest average loss on both new publishers.** A shape change that barely alters entropy is mathematically possible. Learning when to apply it remains a separate question.

[Move the probabilities](https://www.raulv.dev/KAM/attention-shape.html) · [Find the four-key counterexample](https://www.raulv.dev/KAM/attention-dose.html) · [Swap the parts](https://www.raulv.dev/KAM/attention-partners.html)

## The intervention

For one causal attention row let $z$ be the dot scores and $p$ their softmax. Set $x=z-E_p z$ and $h=\max(0,x)$. If the variance of the scores is positive, project out the temperature component with

$$g=h-\frac{E_p[h^2]}{E_p[x^2]}x.$$

Use zero for the coefficient of $x$ at zero variance. The implementation uses a guard at $10^{-20}$. Each of six heads learns one scalar $a$ from zero and uses $t=\tanh(a)$. The projected scores are $z+t g$. The derivative of Shannon entropy at zero is $-\operatorname{Cov}_p(z,g)=0$, since $xh=h^2$. Both linear pieces are strictly increasing for $|t|<1$. Finite edits can change entropy. Changes in trained queries or keys can change rankings.

## Fresh-publisher test

Six paired starts (7311–7316) trained each arm for 256 AdamW updates at 0.002. A batch contained 64 Web windows of 64 next-token targets, giving 1,048,576 targets per start. The two-block decoder has width 48, three heads per block and vocabulary size 2,046. Dot has 261,246 parameters. Each variant has six more. Token and update counts match, computational costs differ. The score transformations are plain dot D, learned temperature T, hinge at zero H, hinge at the attention-weighted mean C and projected hinge P. A trailing zero in the [scores](scores.csv) removes the trained coefficient while retaining all other parameters.

Node.js contributed 295 windows from 92 articles over 84 dates. Apache Arrow contributed 399 from 109 articles over 104 dates. We used dated technical blog posts with a snapshot cutoff of December 31, 2024. Screening rejected exact 32-token overlaps with prior banks and among accepted 129-token blocks. The final 65 tokens of each block supplied one window. The study tests publishers in related genres. Dates may overlap training and exact matching cannot exclude paraphrases.

| Panel | Targets per start | PPL, D / T / P | Top one, D / T / P |
|---|---:|---:|---:|
| Node.js | 18,880 | 67.9065 / 67.9587 / 67.9105 | 35.5606% / 35.5659% / 35.5614% |
| Apache Arrow | 25,536 | 76.4618 / 76.5262 / 76.4668 | 33.3229% / 33.3164% / 33.3209% |

Perplexity is the exponential of mean natural-log loss. [All paired contrasts](contrasts.csv) report millinats saved per token. The four primary P comparisons to D and T required ≥5, a positive lower adjusted interval, five agreeing starts and a positive pooled effect after deleting any one day. The secondary and coefficient ablation families required ≥1. The intervals use 50,000 paired publication-date draws within publisher, preserving target counts and averaging predictions' log scores across starts. The percentile tails divide 0.025 by family size (4, 8 or 8). None passed the full improvement or harm criteria. This leaves smaller effects unresolved.

## A bound and a counterexample

Let $u$ be the derivative of a downstream scalar objective with respect to the attention probabilities. Removing its constant and linear-in-score components gives $r$. Among zero-mean logit directions of weighted norm at most one with zero initial entropy derivative, the sharp maximum first derivative is $\sqrt{E_p[r^2]}$. Projection onto the hinge can leave a strict gap. With probabilities proportional to $(1,2,4,8)$ and utilities $(1,-1,1/4,0)$ the squared opportunity is $13/60$, while the bend captures zero. The projected hinge is sufficient for exactly three distinct score levels when utilities agree within each level. See [the proof](Fisher.lean) and [synthetic check](check.py).

## Training diagnostics

On 64 fixed Web windows and six starts, [trained-head measurements](heads.csv) and [gradient projections](ceiling.csv) distinguish signal strength from the amount a single direction can express. Each layer was reset to unmodified dot probabilities separately. The rest of the trained projected-hinge decoder retained its weights and executed normally. Differentiate the sum of all 64 correct-token log probabilities, including effects on later predictions.

At step 256, 52.02% of centered squared utility survived removal of temperature. Of that remainder an answer-aware slope per query captured 19.30%. With a single signed coefficient per head, even the best fit to those same examples captured just 0.0128%. These are local gradient projections. They do not estimate perplexity improvements.

[Matched interventions](dose.csv) moved equal total variation mass along the signed projected hinge, temperature and four randomly permuted and reprojected controls. The cap made both signs and a doubled step feasible. At step 256 the matched paths retained 81.59% and 98.56% of the trained change by layer. The original size helped 2/6 and 3/6 starts. [Individual starts](dose-by-start.csv) show the disagreement. The entire assessment reuses training examples. No population inference follows from these measurements.

![Matched probability displacements by layer](../../../demo/attention-dose.svg)

## Component swaps

Two separately trained dot decoders replayed a common set of examples in fixed or shuffled order and then received the same final training segment. On previously inspected React and Tidyverse panels we transferred all eight subsets of first-layer queries and keys, values and output map, and normalization, in both directions. Adding the donor's values, output map and normalization increased mean cost over moving queries and keys alone in all four panel-direction combinations. Only one direction consistently cleared the additional-cost rule. See [absolute scores](transfer.csv) and [contrasts](transfer-contrasts.csv). This result concerns cross-model compatibility.

## Verification and scope

Use Lean and Mathlib 4.23.0. Run `lake env bash verify.sh` in this folder from an environment with Mathlib installed, or run `lake env bash /path/to/verify.sh` from the Mathlib project. The script builds [Transport](Transport.lean), [Hinge](Hinge.lean) and [Fisher](Fisher.lean) in order, treats warnings as errors and checks the axiom lists. Run `python3 check.py` with PyTorch 2.7.1 for the deterministic synthetic tests. The aggregate tables support inspection of the published measurements. Full model weights, raw documents and per-example records are omitted.
