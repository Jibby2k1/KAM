# E469 balancing shared-positive mass

Two queries assign opposite scalar scores `w k` and `−w k` to the same finite inventory. Their ordinary half-sum log-softmax objective at zero has derivative `(mean B−mean A)/2`, since the two partition derivatives cancel. Uniform positive weighting gives shared masses `r/(p+r)` and `r/(q+r)` for `r` shared, `p` first-exclusive and `q` second-exclusive keys. Their mean is `γ`. Reallocating each endpoint’s unit target mass to `γ` shared and `1−γ` exclusive preserves total shared mass across the twin and keeps uniform weights within each group. It assigns positive mass to every original supported key when present.

The derivative becomes exactly `(1−γ)(mean second exclusive−mean first exclusive)/2`. The common positive-key term cancels. If every first-exclusive key exceeds every second-exclusive key and both sets are nonempty, the reweighted derivative is strictly negative. The finite log-partition calculus, the positive ridge and the scalar mean value theorem give one unique strict global minimizer at `w>0`. The shared keys remain in both candidate log partitions, so their values can still change curvature and the size of the best weight.

The matched swapped control exchanges the original endpoint shared masses and spends the same aggregate mass. Its derivative includes `(mass B−mass A) × mean shared / 2`. This term does not cancel under unequal masses. The balanced slope exactly averages the original and swapped slopes.

## Six-key check

| Weighting | First shared mass | Second shared mass | Derivative at zero |
| --- | ---: | ---: | ---: |
| Original uniform | 1/3 | 1/4 | +1/2 |
| Balanced | 7/24 | 7/24 | −85/96 |
| Swapped control | 1/4 | 1/3 | −109/48 |

The E464 keys are `2,1,0,−1,−2,−33`, with the end key shared and exclusive means `3/2` and `−1`. All three weightings keep total shared mass `7/12`. The swapped weighting also flips the sign in this example. This is why it controls equal mass while leaving the common-outlier sensitivity in place. The positive minimizing sign fixes E464’s exclusive reversal. E464’s separate top-five obstruction remains for this scalar score family.

The theorem uses a single shared scalar handle, opposite query fields and an exact finite identical inventory. Unequal positive mass is one concrete objective issue in that setting. Multidimensional or factored training can change multiple competing margins at once. This proof supplies no generalization, retrieval completion, natural training or reader guarantee.

## Reproduce

Use Lean 4.23.0 and built Mathlib at `37df177aaa770670452312393d4e84aaad56e7b6`, plus Python 3.11 or later. The parent E449 and E464 files are pinned exactly. The audit treats warnings as errors and checks every new theorem’s standard Lean assumptions. The Python fixture independently evaluates exact rational allocations and slopes across varied arities and outliers, and solves 36 stationary weights using 75-digit Decimal arithmetic.

```sh
./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

`NATIVE_DESIGN_E469.md` gives a separately prospective paired experiment. No native data, fitted model, corpus labels, GPU or cluster allocation are part of this package.
