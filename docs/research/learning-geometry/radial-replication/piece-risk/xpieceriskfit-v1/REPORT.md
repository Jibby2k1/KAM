# Protecting unseen continuations helps on the web and costs on bills

Would it help a predictor to know when two adjacent token pieces belong together? We supplied a single bit computed by an alphabetic fragment rule. On the positions considered here the rule is determined by the two tokens. The bit contains no additional information once we know that pair. A small predictor can still benefit if the bit helps organize sparse training observations.

![Log loss on four panels, including the cost on unseen continuations](backoff.png)

**The cross-source test failed.** After selecting a single weight per method on separate development data, protecting unseen continuations beat direct pair backoff on both sources. But it lost to ordinary interpolation on BillSum. These are count models with a shared vocabulary. No conclusion about a KAM advantage follows.

## Why the extra step failed

Predict the next token from the two most recent pieces. When counts are sparse we give some weight to a fallback model using just the current piece. The extra step inserts an estimate using the current piece and the timing bit before backing off to the current piece alone.

Write N for the number of observations of a context and T for its distinct continuations. A target observed r times receives probability (r + Tq)/(N + T), where q is its fallback probability. If the context was never seen, use q directly. The final fallback is a unigram with half a count per vocabulary item.

A target unseen after the current piece and bit is necessarily unseen after that exact pair. Passing through the extra context then multiplies its baseline probability by T/(N + T) when N is positive. The cost is log(1 + N/T). On XSum and arXiv, 10.27% and 13.02% of targets fell into the unseen group. They added 189 and 278 millinats per target across the full panels, erasing savings of 57 and 40 on seen continuations. Excluding the exact pair’s observations from the extra context recovered only 2.9% and 2.1% of the deficit.

## A correction with a testable guarantee

Let S contain all continuations observed after the current token and bit. Let B denote the extra model and C the current-token model. On S use B(y) × C(S)/B(S). Outside S use C(y). If S is empty, keep C. This sums to one because the protected part still has mass 1 − C(S). It leaves every unseen target probability unchanged. We checked all 4,092 conditional distributions and exact equality outside S. With full replacement, savings were +15.36 millinats on XSum and −3.93 on arXiv. A guarantee on one subset cannot control the other subset.

## Does it travel?

We fitted one mixture coefficient per method using 4,096 separate news and 4,096 medical windows. We minimized mean log loss between each candidate and the direct pair baseline, then locked the coefficients before scoring the two additional sources. The unprotected update received 0.339 and the protected update 0.883. A control that repeated the current-token estimate with the same protected set received zero, reproducing the baseline.

| Source | Targets | Direct pair PPL | Ordinary mixture PPL | Protected mixture PPL | Protected savings vs ordinary, millinats per target |
|---|---:|---:|---:|---:|---:|
| BillSum | 216,124 | 195.03 | **181.90** | 187.17 | −28.59 [−31.24, −25.97] |
| C4 | 290,816 | 211.61 | 211.24 | **207.49** | +17.91 [16.61, 19.18] |

The six simultaneous intervals use 50,000 paired percentile resamples of 1,522 BillSum documents or 2,048 C4 hosts, with Bonferroni correction. Protection saved 41.12 [38.28, 44.01] and 19.67 [18.31, 21.01] millinats against the direct pair model. It needed to beat every control on both sources. Retain the source-dependent result and close this version.

These panels were previously examined in other studies. We used the same 32,768 news and medical training windows. We discarded the first eight of 150 targets in each window to remove the fragment detector’s boundary condition. Each remaining target uses its original prefix. This gives 4,653,056 training targets and 290,816 per initial panel. Full 151-token rows had no exact matches across training, development and the two additional evaluation sources. These perplexities use different target positions from the neural timing study.

## Worked example · when a good direction goes too far

For a target with original probability p and corrected probability q, define r = q/p − 1. Moving a fraction t toward the correction saves log(1 + tr) nats. The average loss slope at zero is d = −mean(r). A negative slope is good. Large changes on rare examples can still make a full step harmful.

On arXiv, d was −0.02578 and the second moment M = mean(r²) was 0.09034. The [Lean proof](../xpiecerisk-v1/Risk.lean) gives a sufficient fraction min(½, −d/(4M)) = 0.07134. Using the unrounded values, that fraction must save at least 0.000919 nats on this panel. It saved 0.001640. A full step **lost** 0.003927.

This retrospective calculation uses outcomes. It cannot choose a deployable step without leakage. Our separate transfer comparison used only the development weights. The proof covers positive probabilities in real arithmetic. The [observed moments](moments.csv) come from a separate numerical replay. [Derivation and scope](../xpiecerisk-v1/REPORT.md) · [Axiom audit](../xpiecerisk-v1/audit.log)

## Evidence

[Plan](PLAN.md) · [Locked coefficients](selection.json) · [Loss and perplexity](scores.csv) · [Intervals](comparisons.csv) · [Initial test](../xpiecebit-v1/REPORT.md) · [Excluded-count control](../xpiecebackoff-v1/REPORT.md) · [Full replacement](../xpiecemass-v1/REPORT.md). The aggregate checker recomputes the comparisons, bounds and target counts. Training tables, article rows and document scores remain private.
