# Does seeing the query tell the memory bank which record is useful?

**The scored query leaves much more potential benefit than the matched learned head can capture.** A hindsight chooser that can pick the better fixed counterfactual at each token has **0.00614 nats/token** of headroom over a fair choice. A hindsight chooser restricted to the same record throughout each suffix has **0.000734**, about eight times less. Under the tested representation, giving the learned head the actual query does not improve its choice over giving it the admission query or a shifted-query control. [Previous retention-label comparison](KV_RETENTION_LEARNING.md)

![Matched learning curves and paired utility effects of the scored-query head against five controls](../demo/kv-query-utility.png)

## A matched admission-time and read-time comparison

The experiment reuses the same 320 fit, 140 calibration and 180 audit windows, with two single-layer record swaps per window and disjoint host groups. Each swap holds the exact-record count and the recent causal mask fixed. The outcome is the signed difference in loss between the two counterfactuals for the next token, using an FP32 final affine projection of the frozen model's hidden states.

All three 136-parameter heads use nine admission features and six features defined by identical formulas. The six features use the last query at admission, the actual query before the edited layer, or the query features shifted by 43 positions within the same suffix. Every scored-query feature uses the same incoming state shared by the two counterfactuals. Computing these features requires access to both original candidate records, so their results apply to a reader with both candidates available. The rotated condition tests feature alignment as a diagnostic. Three paired seeds fit 10,240 token labels and select checkpoints on 4,480 labels. The final audit uses 46,080 token-pair outcomes across 171 host groups.

| Comparator against the scored-query head | Gain of the scored-query head (nats/token) |
| --- | ---: |
| Admission-query head | +0.000011 [−0.000062, +0.000083] |
| Shifted-query head | −0.000008 [−0.000114, +0.000080] |
| Current pair attention share | −0.000138 [−0.000360, +0.000045] |
| Current share-weighted value displacement | −0.000127 [−0.000353, +0.000062] |
| Persistent credit | −0.000108 [−0.000296, +0.000091] |

Intervals are simultaneous, with hosts as the paired resampling units. The scored-query head reaches **49.9%** balanced preference accuracy. Calibration selects updates **10, 0 and 10** for its three seeds, with continued fitting reducing training loss and increasing calibration loss. The gate for a follow-up bounded reader test fails.

The per-token ceiling chooses between two already-run, fixed full-suffix counterfactuals. Switching online could change subsequent states, so its realized performance needs a separate experiment. Lean verifies the ceiling relationship using absolute sums and shows a strict gap for opposite-signed loss reductions at distinct queries. [Lean proof](QueryUtility.lean) · [Axiom audit](QueryUtility.audit)

HiPerGator array **55155790** completed all three fixed role replays outside Bala. The replays reproduce the archived original swaps and admission features, with exact agreement for the audit FP32 half-suffix labels. A CPU fixture checks query locality and pair permutation. This is a fixed-swap diagnostic on archived web text. The source-disjoint evaluation remains unopened. [Matched fit and audit](kv-query-utility-audit.json)

## Where the gain appears downstream

For each swap, the loss advantage is the change in the true target's logit plus the opposite change in the log softmax denominator. The individual terms depend on common offsets in the logits. We therefore repeated the diagnostic after subtracting each branch's vocabulary-mean logit. This changes the decomposition and leaves the paired token loss unchanged, as verified in Lean.

In the mean-centered comparison, a chooser using the **true target's logit movement** agrees with the loss preference on **70.6%** of targets and gains **0.00341 [0.00319, 0.00364] nats/token** over a fair choice. That is **55.6%** of per-token oracle headroom. Using the centered log denominator alone gives **+0.000002 [−0.000118, +0.000132]**. The raw-logit decomposition shows a similar pattern, with a larger **65.3%** share for the target term. The centered target-logit agreement is **70.5%** on the 45,102 targets whose literal token is absent from the two swapped records. Correlation between the size of the final hidden-state change and the absolute utility is **0.28**. The output-side evidence points to the direction of a record's effect relative to the predicted token. The true target is available here only in hindsight.

HPG replays **55156180** and **55156570** preserve the original audit inputs and utilities. Both decompositions reconstruct every measured FP32 loss change within **0.000001 nats/token**. The local fit repeats byte-for-byte. [Raw readout audit](kv-query-logit-audit.json) · [Centered readout audit](kv-query-centered-logit-audit.json)
