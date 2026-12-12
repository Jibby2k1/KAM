# When does changing output probabilities improve prediction?

Suppose the model assigns too little probability to a double quote. Raising its score can help, but the resulting probabilities still have to sum to one. Every other token now competes with a stronger alternative. How much can we safely change?

![Illustrative gain and correction cost](balance.png)

The curves use invented three-outcome distributions for illustration and the two score shifts from the experiment. The original model assigns 0.01% probability to a double quote and 2% to a single quote. In the left example the target uses 1% double quotes and keeps single quotes unchanged. The right example has no mismatch. The figure is an algebraic illustration, separate from the fitted networks.

## An exact balance

At a fixed prefix let p be a strictly positive probability vector, q the target distribution and d the proposed vector of changes to logits. The updated model r assigns probability proportional to pᵢ exp(dᵢ). Denote the common normalizer by Z. Then

    log rᵢ − log pᵢ = dᵢ − log Z.

Average this identity under q. Add and subtract the mean change under p and use the identity again under p. The result is

    expected loss saved = ⟨q − p, d⟩ − KL(p ‖ r).

The first term measures whether the change points toward underpredicted outcomes. The second term is the nonnegative cost of changing the model, measured from the original distribution. Positive alignment is necessary. It becomes sufficient precisely when it exceeds the cost. In the right example the first term vanishes for every strength. A constant change to every logit has no effect.

For example, in the left panel at strength one, moving 0.99 percentage points of target mass from the unchanged class into the boosted class contributes about 43 millinats of opportunity. Normalizing the new forecast consumes part of it. Run `python balance.py` for the numeric check against direct expected log ratios.

## Scope

[Six Lean theorems](Tilt.lean) prove normalization, the per-token and expected saving identities, the upper bound under the original model, necessary alignment and the transfer balance. [Axiom audit](proof.log) used Lean 4.23.0 with warnings as errors. Only propext, Classical.choice and Quot.sound appeared. The proof assumes a finite vocabulary, positive normalized original weights, a positive partition and target weights summing to one. Interpretation as an expectation also presumes nonnegative target weights.

The identity applies prefix by prefix. Averaging over a dataset is valid. Replacing all context-dependent probabilities with corpus frequencies generally gives a different quantity. The earlier quote study’s stored scores support the realized gain and mean log normalization. Those earlier records do not separately recover the original model’s mean probability of each edited token, so the plotted KL cost is illustrative. The new calibration study measured both terms directly. These results cannot establish that a particular correction will transfer.
