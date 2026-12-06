# Reduce the feedback budget before fitting another head

Commission a cheaper feedback signal on the previously scored NASA panel. Hold the one-block action set, wrong-report background, checkpoint, and half-life fixed. Track exponentially decayed per-action estimates of loss improvement against the untouched short prediction. Initialize scores to zero, resolving ties by choosing the most recent block. At each target, choose before revealing the target, then update only action scores whose losses were observed after the choice. Decay unobserved scores toward zero. Evaluate three fixed policies without fitting:

1. Observe the chosen action only and exploit the largest stored score.
2. Observe the chosen action only, with 10% uniform exploration. Average over five declared seeds and report individual means.
3. Observe the chosen action and one further block as a counterfactual probe, cycling through blocks in fixed positional order while skipping the selected action.

All policies also have access to the shared short-context loss on the just-observed target. The reference with all six observations uses the published previous-token feedback rule and admits exact parity checks against the previous result. Fixed recency and recent-token overlap are same-budget causal choice controls. Observing an extra probe counts as an extra candidate evaluation. This study measures statistical value of observations on an existing tape and makes no runtime claim.

The commissioning screen is a paired lower confidence bound above zero against fixed recency for a one-observation policy. Report intervals against token overlap and full feedback regardless. Report utilization, switching and repeated seed behavior. Use connected donor groups as before. The operational selection never uses its current target. A positive outcome requires a separate unseen source and inference-boundary trace before advancing the architecture. A null motivates a context credit or selection diagnostic, not adjustment of these settings on already-scored reports.
