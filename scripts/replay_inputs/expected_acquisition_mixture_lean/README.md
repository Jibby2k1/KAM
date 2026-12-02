# E046 · Match expected acquisition by mixing frozen checkpoints

With held-out new-text gains g₀ and g₁ bracketing a target T, select the higher checkpoint with probability w = (T − g₀)/(g₁ − g₀). The mean gain under sampling equals T. Each architecture can obtain the same target using different endpoints and probabilities. Expectations here are over a checkpoint chosen independently of the scored token or passage. Exact evaluation can weight the two endpoint losses directly and avoid Monte Carlo noise.

The same weights mix old-domain loss. The load-bearing constraint is transfer from calibration to held data. If the two endpoints' held-minus-calibration gain errors are bounded by e₀ and e₁, the mixed policy's error is bounded by (1 − w)e₀ + we₁. Bounds for the two architectures add when comparing their achieved gains. This calculation takes the endpoint error bounds as hypotheses. It cannot estimate them or replace a held equivalence check.

The proof of finite weighted averaging formalizes the endpoint-loss calculation. The counterexample uses true-token probabilities ⅓ and ⅔. Randomly sampling a checkpoint gives expected loss −½ log(2/9), while averaging the two probabilities first gives −log(½), which is smaller. Such pooling is a separate prediction policy. The proof also bounds sensitivity to errors in the mixture probability and derives old loss along the two-point curve.

A prospective study uses one calibration panel to choose two bracketing ages and a second to set their fixed mixture probability. New held and old held outcomes are separated from those choices. No native evaluation accompanies this formal package. [Source and matched-policy proposal](E193_PROSPECTIVE.md) · [E176 finite training measurements](https://github.com/Jibby2k1/KAM/tree/main/scripts/replay_inputs/llama_matched_acquisition_retention)

Run with Lean 4.23.0 and the pinned Mathlib v4.23.0 checkout at `37df177aaa770670452312393d4e84aaad56e7b6`. All eleven statements compile with warnings treated as errors and use only standard axioms. A generated exact-rational fixture tests the calibration, transfer, finite expectation and pooling distinction. [Lean source](ExpectedAcquisitionMixture.lean) · [Axiom audit](lean-audit.txt) · [Exact fixture](rational-fixture.json)

```sh
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
