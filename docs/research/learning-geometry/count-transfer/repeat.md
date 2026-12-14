# Why deleting a forbidden repeat can still change the answer

A last-token count model records how often each token follows the current ID x. Suppose we only edit probabilities of IDs absent from the prefix. Since x itself is already present, the repeat x → x cannot be proposed through the edit. Removing its count can still change the smoothing statistics.

## Why the row total cancels

Write S for the eligible IDs and y for the actual target in S. Let a be the count for x → y and C the total of row x over S. Let b be the unigram probability of y and U the sum of unigram probabilities over S. The row has total N and smoothing strength T, the number of distinct observed continuations clipped to at least one.

Before conditioning, the table gives y probability (a + Tb)/(N + T). Its eligible mass is (C + TU)/(N + T). The conditional forecast is therefore

    q(T) = (a + Tb) / (C + TU).

Removing any set of diagonal counts leaves all eligible counts unchanged. When T and the unigram are frozen, **the protected prediction is exactly unchanged**, even though N can change substantially. This applies to every row, including rows without data. For targets outside S the code leaves the base prediction unchanged directly.

## Direction of a type-count change

For fixed unigram and eligible counts, the exact change is

    q(T′) − q(T) = (T − T′)(aU − bC) / ((C + T′U)(C + TU)).

When C > 0 and T decreases, y gains probability exactly when its share of eligible row counts a/C exceeds its share of eligible unigram mass b/U. Lower smoothing puts more weight on the row. If C = 0 then a = 0 and the forecast is b/U independently of T. For a fixed positive base forecast p the one-eighth mixture 7p/8 + q/8 and its log saving are strictly increasing in q. The signs carry through to the score.

## A reversal in row 32

The final training pass uses 614,400 transitions over a vocabulary of 2,046 IDs. Row 32 has 81,228 transitions, 67,863 of which return to 32, with 846 distinct continuations. Deleting just that repeat reduces the distinct count to 845. Keeping the original prior moves the forecast toward the empirical row.

Recomputing the prior changes the conclusion. Jeffreys smoothing gives an original global denominator D = 614,400 + 2,046/2 = 615,423. Whenever 32 is already in the prefix, removing R = 67,863 targets of ID 32 leaves every eligible unigram numerator fixed. Each eligible prior weight is therefore multiplied by D/(D − R). The effective smoothing strength in the original prior coordinates becomes

    845 × 615,423 / 547,560 ≈ 949.73.

This exceeds 846. Thus **when both statistics are recomputed, the direction reverses** on row 32 for each non-tied eligible target with C > 0. The conditional unigram shares did not change. The balance between counts and prior did. This is a statement about individual changes and does not fix the sign of their average.

More generally, if the eligible prior numerators are unchanged, effective smoothing decreases exactly when TR < (T − T′)D. This rescaling alone is inadequate when some removed targets belong to S, such as a prefix without ID 32, or when deleting diagonals for multiple IDs with different eligibility. In those cases the eligible prior proportions can also change.

## Verification and limits

[Repeat.lean](Repeat.lean) checks fifteen results, including finite-sum cancellation, the difference identity, ordering through the mixture and the numerical reversal under the stated inputs. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. The [audit](audit.log) checks each theorem in order, treating warnings as errors and allowing only propext, Classical.choice and Quot.sound.

The counts and model conventions are empirical inputs. Lean does not certify their extraction, the data provenance, floating-point behavior, why repeats occur or what would happen if the model were retrained on edited text. The intervention changes the inference table only.
