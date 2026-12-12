# What do competing tokens contribute to an update?

[Predicting reflected loss from previous text](forecast/README.md)

[How token location affects absolute next-batch loss on PubMed and news](positions.md)

**The effect depends on swap size.** Exchanging the competing tokens produced about 7–12 times the average KL divergence of exchanging confidence. After matching divergence, none of four comparisons established a larger effect for competing tokens. [Read the matched control and its limits](matched.md).

Two models can assign the same probability to the correct token and still learn different things. On a FineWeb training stream, changing the distribution among competing tokens accounted for about 75% of the shift in the relative performance of two updates. On a separate PubMed training stream it accounted for about 93%. This finding concerns the choice between two proposed steps. It gives no evidence of a perplexity improvement or a radial advantage.

![Confidence and alternatives](probability.png)

## A worked example

The next token is A. One model assigns (0.60, 0.35, 0.05) to A, B and C. A second assigns (0.60, 0.05, 0.35). Both incur the same loss of −log(0.60), about 0.511 nats. Their cross-entropy gradients with respect to the three logits are (−0.40, 0.35, 0.05) and (−0.40, 0.05, 0.35). They put different pressure on B and C.

Write s for the correct-token probability and q for the conditional distribution over the remaining tokens. The logit error is (1 − s) times a vector with −1 at the correct token and q elsewhere. At fixed weights the model maps this error to parameter gradients. Swap the scalar confidence or the entire conditional distribution independently. Each combination defines valid probabilities. [Lean identities](Residual.lean) verify the mass and residual algebra, including the two-factor interaction. [Audit](Residual.audit). They do not establish a learning outcome.

## What was measured

Compare [two training paths](../step-transfer/README.md) with the same initialization, text order and first 128 AdamW steps. For 384 more steps, one continues AdamW. The other uses the current gradient scaled by Adam's second moment, preserving each tensor's proposed step length before decay. Both keep Adam's moment estimates.

At 48 times per run, take each recipient in turn. Keep its weights, error-to-gradient mapping, moment histories and step lengths fixed. Change the logit error used to construct both proposals on the current batch, then evaluate each on the next batch before training on it. Define preference as loss after AdamW minus loss after the scaled-gradient step. A positive number favors the latter. A change in preference may be caused by either action.

For preference values a (native), b (confidence exchanged), c (alternatives exchanged) and d (both exchanged), assign half of each possible ordering's marginal change to each factor.

    Confidence   = ((a − b) + (c − d)) / 2
    Alternatives = ((a − c) + (b − d)) / 2
    Sum          = a − d
    Difference   = b − c   (alternatives minus confidence)

## Measured contributions

All losses below are in millinats per token. Average the two recipient paths equally. Each row uses nine starts and 48 matched times per start. The percentage is the ratio of mean alternative contribution to mean total shift. Lower limits refer to the difference in the last equation.

| Training stream | Attention | Confidence | Alternatives | Alternative share | Worst difference across starts | Adjusted lower limit |
|---|---|---:|---:|---:|---:|---:|
| FineWeb | Dot | 0.333 | 1.024 | 75.5% | 0.618 | 0.284 |
| FineWeb | Radial | 0.326 | 0.964 | 74.8% | 0.516 | 0.271 |
| PubMed | Dot | 0.072 | 1.008 | 93.3% | 0.832 | 0.457 |
| PubMed | Radial | 0.071 | 0.939 | 92.9% | 0.760 | 0.415 |

The alternative contribution remained close to one millinat. Confidence contributed less on PubMed, increasing the percentage attributed to alternatives. The same ordering passed after matching each batch's residual norm. Shuffling confidence across examples, rotating alternative labels and fitting a single temperature are descriptive perturbations. They do not match the size of the underlying distribution change. The time curves share a changing learning rate.

## Scope and replication

FineWeb was previously opened. The [PubMed replication](pubmed-plan.md) was specified before downloading the [training shard](https://huggingface.co/datasets/ccdv/pubmed-summarization/blob/6b30a2cae59b11ed77cb19959bffccbbd18e1106/document/train-00004-of-00005.parquet). Its SHA-256 was `57e3a00dddda86e39cf0ea48c96553074d3e021876e5f5c5fb65a353c87d5a85`. We took one 151-token prefix per qualifying article and rejected shared 32-token spans against earlier stream and shifted windows and accepted prefixes. Full article re-encoding verified all 16,384 prefixes. This replication changed the text, seeds, order, length distribution and segmentation mix. It tests a recurring pattern across conditions. Neither dataset measures external benchmark performance.

Bounds use 20,000 paired resamples of 12 chronological blocks conditional on the fitted starts and shared stream, with one-sided .05/4 tails within each study. Adjacent blocks may be dependent. PubMed also required positive total shifts for all starts and lower limits above zero for both architectures. Both passed. The previous decision to keep ordinary AdamW stands.

## Reproduction

Run `python reproduce.py` here with NumPy and Matplotlib. It verifies the effect sizes and bounds and renders the chart from [aggregate batch measurements](measurements.npz). The archive contains preferences and changes in the two action losses. Its axes are dataset, architecture, start, probe time, recipient path, intervention and, for loss changes, action. Intervention order is native, confidence, alternatives, both, the same three swaps at matched norms, shuffled confidence, rotated alternatives and temperature. See the [FineWeb plan](fineweb-plan.md), [FineWeb results](fineweb.json), [PubMed results](pubmed.json) and [intervention code](jac.py). The public reproduction checks the analysis without distributing source documents, token arrays or checkpoints.
