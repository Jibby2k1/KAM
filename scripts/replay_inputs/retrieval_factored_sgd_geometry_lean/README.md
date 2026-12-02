# Exact geometry of simultaneous SGD on a factored score

Let `W=U Vᵀ`, where `U` and `V` have the same finite factor width and may have different row counts. A fixed differentiable training loss has dense derivative `G` with respect to `W`. Under the Frobenius pairing, a first variation `dU Vᵀ+U dVᵀ` gives parameter gradients `G V` and `Gᵀ U`. The proof checks this pairing and the exact quadratic product increment. For simultaneous plain SGD with one scalar step `η`, the change is

\[
W^+-W=-\eta(GVV^\top+UU^\top G)+\eta^2GVU^\top G.
\]

The quadratic term is `η² G Wᵀ G`. Two factorizations with the same `W` and fixed `G` therefore have the same quadratic term, and their *exact* update difference is entirely in the linear-in-`η` factor Gram terms. This is a controlled distinction from scalar overshoot.

For the factor Gram imbalance `D=UᵀU−VᵀV`, the simultaneous update is

\[
D^+-D=\eta^2(V^\top G^\top G V-U^\top G G^\top U).
\]

The first-order terms cancel, but finite-step balance need not persist. With `U=V=e₀` and `G=[[0,1],[0,0]]`, the unit factor Grams start equal and the new imbalance equals `−η²`. Starting both factors at zero is exactly stationary. Starting only `V` at zero instead gives `W⁺=−ηUUᵀG`, which can be nonzero. Starting only `U` at zero gives `W⁺=−ηGVVᵀ`.

## Same training improvement and opposite held rankings

Take `G=[[0,1],[1,0]]` with the linear loss `W₀₁+W₁₀`. Compare `(U,V)=(2e₀,e₀/2)` and `(e₀/2,2e₀)`. Both start at the same `W=e₀e₀ᵀ`, with objective 0. One step sends both objectives to exactly `−17η/4`. For the held score `qᵀ(I+W)(k₊−k₋)`, take `q=(1,1)` and key difference `(1,−2)`. Both start tied. Their post-step held margins are `31η/4−2η²` and `−7η/2−2η²`, strictly opposite for every `0<η≤1`. An independent rational check also shows that a nearby choice with a strict common starting margin `1/10` leads to `102/125` versus `−543/2000` at step `1/10`.

Multiplying both factors on the right by one orthogonal matrix exactly commutes with these SGD steps and preserves the effective score. Reciprocal rescaling `(aU,V/a)` preserves the score for `a≠0`, and commutes with the baseline SGD step when the left and right rates are transported to `ηa²` and `η/a²`. These are exact finite-dimensional plain-gradient statements. They exclude momentum, clipping, weight decay, adaptive preconditioning, finite precision and route changes. In particular they do not establish an explanation for the behavior of the actual AdamW retrieval fits. The project's prior scalar product theorem handles scalar convergence, and the separate AdamW gauge proof handles its own transported-state assumptions.

## Replay

Run `./check.sh "$MATHLIB" "$LEAN" "$PYTHON"` with Lean 4.23.0, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11. The replay checks warnings-as-errors, standard axiom dependencies and generated exact rational tests. The fixture compares direct updates and expanded identities on 96 rectangular matrix cases, uses symmetric finite differences to validate the gradient pairing, and tests the opposite-ranking and balance witnesses over 120 dyadic positive steps. No model weight or training data enters the audit.
