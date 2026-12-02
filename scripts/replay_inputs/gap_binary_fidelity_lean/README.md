# E055 · Binary reader fidelity

E226's GAP serving replay met the registered accuracy equivalence criterion at both workloads. The maximum historical classwise loss shift reached 0.36023 nats against a 0.05-nat allowance. E055 formalizes how numerical fidelity and strict prediction agreement relate for each binary score pair.

Let `s` be the reference signed log odds and `t` the served signed log odds in the same candidate order. The two classwise NLLs at score `s` are `log(1 + exp(-s))` and `log(1 + exp(s))`. The stable loss used by E226 is equal to this formula over the reals, using `s` and `-s` for the two possible correct classes.

- Subtracting the positive-class loss from the negative-class loss recovers the signed score. The two classwise losses move in opposite directions as the score changes. Their absolute shifts sum exactly to `|t - s|`. The larger shift lies between half and all of the log-odds drift. Opposite scores attain the lower endpoint. Hence a 0.05-nat classwise tolerance permits at most 0.10 log-odds drift.
- For a closed score error radius, every admissible served score preserves a strict winner exactly when the radius is below `|s|`. For a closed tolerance on the larger classwise loss shift, the exact threshold is `log(1 + exp(|s|)) - log(2)`. At either boundary a served tie is possible. At 0.05 nats, the classwise criterion guarantees strict prediction agreement when the reference score magnitude exceeds `log(2 exp(0.05) - 1)`, about 0.09762. Conversely, strict prediction agreement can accompany arbitrarily large classwise loss shifts.
- For raw letter margins `m₀` and `m₁` in E226's two presentation orders, the mirrored reference is `(m₀ - m₁)/2`. The positional center for the item is `(m₀ + m₁)/2`. With a fixed offset, either assigned orientation has absolute score error equal to the offset's distance from the item center. Add any certified served-score perturbation bound to this positional error to bound both losses and, when their sum is below the absolute mirrored margin, certify the same strict winner.

The proof applies to finite real-valued scores and exact arithmetic. Applying it to a serving implementation requires a bound for its realized score perturbation. The reference comparison, ties under the implementation's policy, and aggregate outcome or latency gates remain empirical questions. E048 established a general target-centered NLL envelope. E055 adds the exact both-label identity, converse, tie threshold, and E226 centering specialization.

## Replay

Use a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6` and Lean 4.23.0.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake
```

The check verifies the source hashes, recompiles with warnings as errors, compares the regenerated audit, and verifies that all eleven public theorems use only standard axioms.
