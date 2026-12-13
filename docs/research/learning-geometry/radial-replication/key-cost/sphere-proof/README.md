# When is a radial score just a query shift?

For one head, write the unscaled score as **q·k − c(k)** with **c(k) = ‖k‖²/2**. Approximating c on development keys by an intercept a and a linear term b·k leaves a signed residual r. Two exact identities explain the intervention.

- **q·k − c(k) = (q − b)·k − r(k) − a**. Adding r to the native radial score leaves a dot score with a shifted query, up to the common constant −a.
- **r(k) = ‖k − b‖²/2 − (a + ‖b‖²/2)**. Keys on the same sphere around b have identical residuals. If all visible keys are equally far from b, the residual contributes nothing to their relative scores.

The converse also holds. On a fixed set of keys, the radial score agrees with the dot score for q − b up to one row constant if and only if all those keys have the same squared distance from b. In one dimension the keys −1 and 1 meet this condition around zero. Adding 0 makes it impossible to put all three at the same distance from any center. This statement concerns a fixed query shift and unchanged keys. It leaves open whether another representation can realize the same predictions.

## Moving the origin

Translate each key by t. The new cost is c(k) + t·k + c(t). Set **b′ = b + t** and **a′ = a − b·t − c(t)**. Direct substitution gives r′(k+t) = r(k) for every key. For a radial head, also translate q by t. The edited score with any residual weight changes by q·t + c(t), common to all keys. For a dot head keep q fixed. The corresponding edited score changes by q·t. A common scale factor retains these row shifts, and softmax cancels them on the same finite visible set.

This is why subtracting the whole raw cost and editing only the fitted residual answer different questions. A change of origin can change raw cost differences between keys even when the radial probabilities remain exactly the same.

## What refitting guarantees

Compensating coefficients preserves the sum of squared residuals and carries every least-squares minimizer to a minimizer on translated keys. The midpoint identity shows that any two minimizers agree on every fit key. Otherwise their midpoint would lower the objective. Full column rank of the design including the intercept makes the coefficients unique, and translation preserves that rank. Thus independently solving the translated full-rank problem produces the same residual for every translated key, including held-out keys. If the design is deficient, the compensation formula still works, but another minimizer could extrapolate differently.

The proof uses real arithmetic in finite coordinates, unregularized least squares with an intercept and the same fit samples. It assumes minimizers where invoked. Rank tolerance, approximate solves, finite precision and extrapolation require empirical checks. The proof gives no prediction about whether changing a score improves loss. Downstream layers can amplify small differences.

[Lean source](KeyCost.lean) · [Compiler and axiom audit](audit.log)

Reproduce with Lean and Mathlib 4.23.0 in a configured project using `lake env lean -DwarningAsError=true KeyCost.lean`. The 22 declarations print their axiom dependencies. Only propext, Classical.choice and Quot.sound occur.
