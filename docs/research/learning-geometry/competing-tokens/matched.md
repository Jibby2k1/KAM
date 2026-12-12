# Equalizing the size of each probability swap

The competing-token effect exceeded the confidence effect in **zero of four** comparisons under the prespecified decision rule. The original interventions moved different amounts of probability in the KL sense. After matching, neither superiority nor equivalence is established.

![Size and effects](matched-match.png)

[Plan](matched-PLAN.md) · [Intervention](matched-jac.py) · [Estimates](matched-results.json) · [Batch aggregates](matched.npz) · [Verification script](matched-check.py)

Run `python matched-check.py` with NumPy. The archive stores KL measurements and changes from native action losses in millinats per token for native, confidence, alternatives, matched confidence and matched alternatives. KL measurements use nats and store original divergences, interpolation coefficients and matched divergences in that order. Within each pair confidence comes first.

## Design

Keep the model and training step fixed. Exchange only the probability of the correct token or only the conditional probabilities of all remaining tokens between the two paths. Measure forward KL from the recipient's original predictions to each hybrid, averaged over valid positions. Keep the smaller swap intact. Interpolate toward the larger swap from the original predictions using a batch-wide coefficient and 18 bisections. Use the same trained states, Jacobians, Adam histories, step lengths and probes as the original two studies.

If the correct token has native probability s and the remaining tokens follow q, changing to t and r costs the binary KL between s and t plus (1 − s) times KL from q to r. [Lean](RelativeEntropy.lean) proves this finite-sum identity for positive masses with normalized source conditional. [Axiom audit](RelativeEntropy.audit). The interventions use full-support softmax probabilities.

Preference is next-batch loss after AdamW minus next-batch loss after the scaled gradient. The contrast below is preference after a confidence swap minus preference after an alternative swap. Positive means the alternative swap reduces relative preference for the scaled gradient more. The first two columns measure average distribution displacement. All values are in millinats per target. Equal batch KL leaves position-specific changes and parameter gradients free to differ.

| Training stream | Original confidence KL | Original alternative KL | Original contrast | Matched contrast | Worst start | Adjusted lower limit |
|---|---:|---:|---:|---:|---:|---:|
| FineWeb · dot | +9.0767 | +60.6046 | +0.6913 | +0.0398 | -0.0603 | -0.0178 |
| FineWeb · radial | +8.7160 | +58.7384 | +0.6386 | +0.0149 | -0.0200 | -0.0213 |
| PubMed · dot | +8.6600 | +101.7811 | +0.9359 | -0.0123 | -0.0789 | -0.0788 |
| PubMed · radial | +9.0041 | +103.2295 | +0.8679 | -0.0010 | -0.0487 | -0.0788 |

## Absolute action losses

Change from using the native error, averaged equally over both recipients. Positive means the particular action got worse. The matched preference test is a difference of these changes.

| Stream | AdamW confidence | AdamW alternatives | Scaled confidence | Scaled alternatives |
|---|---:|---:|---:|---:|
| FineWeb · dot | +0.3455 | +0.3491 | +0.3046 | +0.3480 |
| FineWeb · radial | +0.3065 | +0.3184 | +0.3453 | +0.3721 |
| PubMed · dot | +0.0601 | +0.2440 | +0.0533 | +0.2249 |
| PubMed · radial | +0.0512 | +0.2229 | +0.0573 | +0.2281 |

Bounds use 20,000 paired block draws over 12 time blocks conditional on the nine starts with .05/4 lower tails. Both streams were opened before this test. All action endpoints and recorded paths were verified against the earlier runs. This experiment measures a one-step preference on two known streams. It cannot establish optimizer quality on fresh data.

## Interpretation

The original result holds for the full differences between these trajectories. It gives no evidence of greater sensitivity to alternatives per equal change in batch KL. Matching this way also changes the intervention along its interpolation path. Other budgets could give different outcomes. On PubMed the matched alternatives still caused more absolute loss for both actions than matched confidence did. The difference between actions largely cancels this damage. The absolute comparison is descriptive. Keep ordinary AdamW.
