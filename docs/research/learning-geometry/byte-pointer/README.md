# A decoder can learn when to copy

On 227 previously examined Journal of Open Source Software papers, a 97-parameter gate improved ordinary next-token prediction with both dot and radial attention. It also beat a single copy weight chosen in hindsight on those same papers. Two-token counts still predicted better. The transferable result here concerns the copy mechanism. A unique benefit of radial attention remains unproven.

![Training curves and prediction gains on JOSS](../../../demo/byte-pointer.png)

## From bytes to whole-token forecasts

Take “the cat sat on the ”. The last four visible bytes appeared earlier. Their earlier continuation votes for “c”. The address is a fixed exact match. A linear function of the final decoder state followed by a sigmoid chooses the copy weight. When no match exists the model uses its original distribution.

Suppose the decoder assigns 20% to all tokens beginning with “c”, including 5% to “cat”. A unanimous vote for “c” with weight 30% changes that group's probability to 0.7 × 0.2 + 0.3 = 0.44. The share of “cat” inside the group stays one quarter, so its probability becomes 11%.

For a token with probability p, total leading-byte probability b, vote v and gate m, the adjusted probability is

    p′ = p (1 − m + m v / b).

Summing over one byte group gives (1 − m)b + mv. Summing across bytes gives one. Positive probabilities and a gate strictly between zero and one preserve within-group odds. The observed token gains probability exactly when v exceeds b. [Lean source](BytePointer.lean) and [axiom audit](BytePointer.audit) verify these algebraic statements. They do not establish learning or generalization.

## What improved

The [earlier test](../byte-readers/README.md) evaluated one byte per window. Here every target token contributes to training and evaluation, including positions with no match. Lower bits per byte is better.

| Encoding and score | Raw | Fixed 30% trained | Learned | Shifted control trained | Counts |
|---|---:|---:|---:|---:|---:|
| Original, dot | 2.65412 | 2.59677 | **2.58324** | 2.65445 | 2.17709 |
| Original, radial | 2.64024 | 2.58276 | **2.56988** | 2.64013 | 2.17709 |
| Free merges, dot | 2.59588 | 2.54683 | **2.53188** | 2.59747 | 2.29041 |
| Free merges, radial | 2.59592 | 2.54708 | **2.53186** | 2.59746 | 2.29041 |

The shift moves each retrieved position halfway around the visible prefix. It preserves the number of matches, and its gate has the same parameter count. Its mean weight on active JOSS positions fell to about 0.1%. The true gate assigned 34% on the original encoding and 41% with free merges. The gate's input is the decoder state. It does not see the correct answer or explicit vote quality.

| Learned savings over fixed, millibits per byte | Mean | Adjusted interval |
|---|---:|---:|
| Original, dot | 13.53 | 12.11 to 14.94 |
| Original, radial | 12.89 | 11.49 to 14.30 |
| Free merges, dot | 14.96 | 13.56 to 16.43 |
| Free merges, radial | 15.22 | 13.84 to 16.70 |

All twelve planned comparisons against raw, fixed and shifted passed the one-millibit threshold at the lower limit, with positive differences in each seed. The learned gate also beat the fixed rule on FineWeb-Edu, C4, arXiv and PubMed in every cell. The JOSS improvement concentrated at matching positions. Inactive positions cost an additional 0.8 to 1.7 millibits per overall byte. There is no demonstrated benefit beyond repeated evidence.

## Could a better constant do the same thing?

In a post hoc check, keep the learned model frozen and give a single scalar access to every JOSS outcome. The gain in nats is the sum of log(1 + m d) over matches, where d = v/b − 1. Its second derivative is the sum of −d²/(1 + m d)². Concavity lets us find the optimum by bisection on the derivative and bound the remaining gap with a tangent. A vote miss makes weight one impossible.

The best constant on each learned model averaged 35.8–36.1% on the original encoding and 39.4% with free merges. The case-specific gate still saved 13.0–13.9 millibits per byte on average across seeds, depending on the model. It beat the hindsight constant in every fit, including when the constant was optimized separately on the raw and fixed checkpoints. This comparison uses test outcomes only for the diagnostic bound.

## Scope and audit

Each fit saw the same 16,384 Web training windows, 512 updates, and one of three paired initializations. The JOSS panel contains 2,567 windows, 355,018 target bytes, 31,992 active original token positions and 22,602 active free-merge positions. Training and test sources differ. Prior experiments had used the evaluation panels. Intervals use 16,000 paired paper draws, .025/12 tails and three fixed fits. The gate adds 96 weights and one bias. The copying operation also requires a lookup and probability aggregation. There is no equal-runtime claim.

[Design](PLAN.md) · [Scores](summary.json) · [Learning traces](trace.json) · [Constant comparison](CONSTANT.md) · [Oracle scores](oracle.json) · [Replay notes](CHANGE.md)

Run python3 check.py to audit aggregate identities. Trace blocks contain loss, mean active gate and mean active log gain, averaged over 32 updates. Oracle triples are optimal constant, excess bits per byte over learned, and the tangent error bound in total nats. Source files document the experiment with shared model definitions in [byte-readers](../byte-readers/). Raw text, per-window arrays and model receipts remain private. The original model states replayed exactly. Independent reductions reproduced the twelve interval pairs.
