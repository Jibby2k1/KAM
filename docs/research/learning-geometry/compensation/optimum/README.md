# Why a reader can learn to compensate for its memory

[Lean proof](Mixture.lean) · [Compiler and axioms](audit.log) · [Interactive demonstration](https://www.raulv.dev/KAM/compensation.html)

**A memory-assisted system can predict the true probabilities exactly and still learn to favor the wrong word when its memory is removed.** This can happen at the best possible value of the training objective, even with unlimited data and perfect optimization.

## An example with two words

At one fixed context, suppose the next word is A 55% of the time and B 45% of the time. The bank always votes for A. Give it 15% weight. The system needs to predict 55% for A. This leaves the model to supply only 40 percentage points out of its 85. That is 8/17, or 47.06%.

| Prediction | A | B | First choice |
|---|---:|---:|---|
| True frequencies | 55% | 45% | A |
| Memory | 100% | 0% | A |
| Optimal reader alone under the mixed objective | 47.06% | 52.94% | B |
| Same reader with memory | 55% | 45% | A |

The combined prediction is exactly calibrated in this context. Removing memory reverses the top choice and adds 0.01263 nats per prediction. Here the bank favors the more common word. No misleading examples or learning failures are required.

## The general result at one context

Take a finite vocabulary. Let q give the true probability of each token with every entry positive, v a fixed vote distribution, and 0 < a < 1 the fixed mixing share. Let the standalone model choose any probability vector p. The combined prediction r = (1−a)p + av must assign at least bᵢ = avᵢ to each token. Conversely, every distribution satisfying these lower bounds is feasible. To recover p, subtract b and divide by 1−a.

The mixed log loss is the entropy of q plus the KL divergence from q to r. It optimizes the **combined prediction**. Its unique optimum is

    r*ᵢ = max(bᵢ, c qᵢ),    with c chosen so the entries sum to one.
    p*ᵢ = (r*ᵢ − bᵢ)/(1 − a).

The sum of the maxima varies continuously from a at c = 0 to at least one at c = 1. At an unfloored coordinate, qᵢ/r*ᵢ = 1/c. At the floor, this ratio is at most 1/c, and a feasible alternative can only raise that coordinate. The inequality log x ≤ x−1 therefore gives

    Σ qᵢ log(rᵢ/r*ᵢ) ≤ Σ (rᵢ−r*ᵢ)/c = 0.

The inequality is strict if a positive candidate differs anywhere from r*. Any zero coordinate of r costs infinite loss under full support. When qᵢ ≥ bᵢ for all i, the combined optimum can equal q. Even in this case the bare optimum equals q **if and only if v = q**. In general, if p* = q then all combined coordinates are strictly above the floors, so normalization forces c = 1 and hence v = q. Conversely, v = q makes p = q optimal.

## Scope of the proof

The seven Lean statements establish existence of a normalizing scale, a coordinate bound, strict optimality over positive feasible alternatives, recovery of a probability vector, the necessary and sufficient conditions described above, and the exact two-word arithmetic. The full-support convention for infinite loss at zero and the decimal KL example are explained separately. A finite-logit softmax can approach boundary probabilities without attaining them. Real models share parameters across contexts. The proof neither requires nor demonstrates that our trained models reached this optimum.

Run `bash proof.sh` with Lean 4.23.0 and matching Mathlib on the import path. The checked log records only standard axioms. The derivation followed the training experiment.

