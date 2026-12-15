# Did the edit push too hard or in the wrong direction?

Start with the same trained model after removing its learned spline bends. Write p for the predicted token probabilities and d for the change in each output score when we restore those bends. At scale t, add t d to the original scores and apply softmax. Let q be the resulting probabilities. Our path is a straight line through output scores. Changing an internal weight can follow a different path.

## A prediction has a direction and a cost

The softmax formula gives

    qᵢ = pᵢ exp(t dᵢ) / Z,     Z = Σ pᵢ exp(t dᵢ).

For the actual next token y the log loss saved is t dᵧ − log Z. Subtract and add the average score change under p. Define A = dᵧ − Σ pᵢ dᵢ. The exact result is

    loss saved = t A − KL(p ‖ q).

The divergence uses the original probabilities as weights. It is nonnegative. Giving all scores the same boost changes nothing. Lifting the target by more than the original weighted average helps only when the lift also covers the redistribution cost.

Take p = (0.5, 0.5) and d = (2, −2). Suppose the first outcome occurs 60% of the time across these forecasts. Average A is 0.4. At full scale, the divergence is log cosh(2) ≈ 1.325, so loss *increases* by 0.925 nats. At one tenth scale it is log cosh(0.2) ≈ 0.020, so loss falls by about 0.020 nats. A useful direction can be taken too far.

## What can the comparison establish?

If average A is nonpositive, no positive common scale along this output path can improve mean loss on this sample. If it is positive, differentiating log Z at zero gives Σ pᵢ dᵢ, so sufficiently small positive steps help. This derivative argument assumes a finite collection of finite scores. It does not grant a useful effect size or a way to select a scale on fresh examples.

[Lean proof](Lift.lean) · [Axiom audit](Lift.log). The four statements cover nonnegativity on positive normalized finite distributions, the log ratio of a tilted probability, the divergence identity given a shared normalizer, and the strict improvement criterion. The derivative argument and empirical interpretation are outside the formal proof.
