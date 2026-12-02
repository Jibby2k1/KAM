# Mean-positive ranking margin updates

This standalone Lean module derives a single-query update for the mean-positive objective used by the E424 masked log-softmax ranker. With real logits `s` over a finite eligible pool and a nonempty gold set `S`,

```text
L(s) = log sum_j exp(s_j) - (sum_{j in S} s_j)/|S|.
```

The audited coordinate derivative is `p_i−1[i∈S]/|S|`. Taking the same gradient step on every independent logit coordinate gives the exact change in the margin `s_a−s_b` for a gold `a` and non-gold `b`.

```text
margin_after − margin_before = η (1/|S| + p_b − p_a).
```

A tie separates strictly when `η>0`. Shrinkage occurs exactly when `p_a−p_b>1/|S|`. A single gold label always increases the margin. With two gold labels and three logits `(ln 8,0,0)`, the first gold versus the lone non-gold starts at the positive margin `ln 8` and shrinks by `η/5`. The checked latter example is one explicit realization, independent of experiment outcomes.

For a nonnegative margin `m`, the softmax gap satisfies `p_a−p_b ≤ (exp m−1)/(exp m+1) ≤ m/2`. The first inequality adds nonnegative denominator mass. The second follows because the derivative of the intermediate ratio is everywhere at most `1/2` and its value at zero is zero. Consequently every direct independent-logit step with `0<η≤2` makes a nonnegative gold/non-gold margin strictly positive, even in the cases that shrink. This is a sufficient step bound for this direct Euclidean update.

The shared-parameter section models a finite-dimensional linear score difference with templates `x` and `z` for training and held comparisons. One logistic gradient step adds `η/(1+exp(w·x))` times `x` to `w`. The held margin changes by that positive scalar times `x·z`. Its sign can oppose the training direction. With training template `(1,0)`, held template `(-1,1)`, and start `(0,1/5)`, a unit step moves the training margin from `0` to `1/2` and the held margin from `1/5` to `−3/10`.

The direct-order guarantee applies to an isolated query with independent direct logits and its exact gradient. Tied features, shared query/key parameters, optimizer state, finite precision and coupled minibatch objectives are outside that guarantee. The shared counterexample is for one binary logistic update with fixed linear features. This module studies the mean of individual gold log probabilities. The grouped gold-mass objective uses a different loss.

## Verification

Use Lean 4.23.0 and built Mathlib v4.23.0 at revision `37df177aaa770670452312393d4e84aaad56e7b6`.

```bash
./check.sh /absolute/to/mathlib /absolute/to/lean python3
```

The check verifies the source and receipts, compiles with warnings treated as errors, reproduces the axiom report for all 15 public theorems and replays a Python standard-library rational enumeration. The private derivative helper is covered through the public softmax-gap proof. The independent replay checks 331,740 exact direct steps and 46,875 shared dot-product steps. It uses the rational lower bound `ln r ≥ 2(r−1)/(r+1)` from the positive atanh series for `r≥1`, so it never approximates the direct margin by floating point. The source archive contains no native data or hardware results.
