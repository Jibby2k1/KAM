# Why a better teacher match can cost log score

Fix a prefix. Let T be the teacher distribution and P and Q the student distributions before and after a change. Students assign positive probability to every token on the shared finite support. For token i, let g(i) = log Q(i) − log P(i). A positive gain means lower log loss.

Subtracting the two forward KL divergences cancels the teacher’s entropy. The KL saving is the teacher’s expectation of the score change.

    KL(T ‖ P) − KL(T ‖ Q) = Σᵢ T(i) g(i).

If the next token is y, the score gain is g(y). The exact gap is

    KL saving − observed gain = Σᵢ T(i) [g(i) − g(y)].

With any actual next-token distribution D the corresponding expected gap is Σᵢ [T(i) − D(i)] g(i). If the teacher equals D, the two expected gains coincide. A single observation can still disagree. When conditional scores apply only on eligible targets, compare the same subset and use identical weights before averaging across prefixes.

## Two tokens

Suppose the first token occurs. The student moves from (0.75, 0.25) to the teacher’s exact probabilities (0.50, 0.50). The KL saving is 0.144 nats. The observed log score falls by 0.405 nats.

## Three tokens, with the teacher itself best on the observed token

| Distribution | Observed A | B | C |
|---|---:|---:|---:|
| Teacher T | 0.50 | 0.25 | 0.25 |
| Old student P | 0.40 | 0.05 | 0.55 |
| New student Q | 0.30 | 0.35 | 0.35 |

The teacher gives A the highest probability of the three forecasts. The new student assigns less probability to A than the old student did. Its log score falls by 0.288 nats. Yet correcting the large underestimate of B outweighs the losses on A and C under the teacher’s weights. The KL saving is 0.230 nats.

The proof compares products of rational numbers. Multiplying the KL saving by four gives the log of (0.30² × 0.35²)/(0.40² × 0.05 × 0.55), which is positive because the ratio exceeds one. The observed gain is log(0.30/0.40), which is negative.

## Scope

[Teacher.lean](Teacher.lean) verifies the identities, strict score ordering, positivity and normalization of the example distributions, and all sign claims in the two examples. Teacher entries may be zero in the identities, contributing zero. Rounded numerical magnitudes are illustrative. These are statements about forward KL at a fixed prefix. They do not identify an empirical failure mode, establish calibration, or make a general claim about distillation.

Run `sh teacher.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. Warnings are errors. The [audit](teacher.log) checks all eight theorems in order and allows only propext, Classical.choice and Quot.sound.
