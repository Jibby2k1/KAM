# How much can whitespace change a language model comparison?

[Key penalty on two independent code collections](../penalty/README.md)

In [equal-budget mixed training](../online/README.md), dot scored 231.77 perplexity on BillSum and radial scored 242.58. Whitespace made up **17.8% of targets and accounted for the entire average gap** to rounding. This diagnostic revisits the same openings after seeing that loss. It measures prediction on legislative text. It cannot establish a difference in reading comprehension.

![Loss contributions and fixed-target comparisons for both training samples](layout.png)

## Add the losses before comparing perplexities

For each token class, multiply its share of targets by its mean difference in negative log likelihood. Those contributions add to the full loss difference because each target belongs to exactly one class. Exponentiating the sum gives the ratio of perplexities. Here exp(0.045568) is about 1.0466.

| Target class in priority order | Targets | Radial minus dot within class | Contribution to total |
|---|---:|---:|---:|
| Pure whitespace with line break | 6,025 | +114.753 | +3.028 |
| Other pure whitespace | 34,597 | +280.865 | +42.563 |
| Contains ASCII capital | 94,769 | −10.894 | −4.522 |
| Contains ASCII digit | 10,083 | −1.728 | −0.076 |
| Remaining | 82,826 | +12.611 | +4.575 |

All differences are millinats per target. Positive favors dot. Across 1,522 openings of 150 targets each, whitespace contributed +45.591 and other tokens −0.023. **Cancellation matters.** The other-token contribution was −6.94 in training sample A and +6.90 in B. We used nine paired starts and two orders in each sample. Both samples mix news and PubMed. All scores precede prefix correction.

## Change the prefix and keep the answer fixed

We selected a long whitespace run using the [eligibility rules](PLAN.md). Of 1,492 eligible bills, 1,346 changed under both edits. In each, we scored the same non-whitespace tokens in the next 12 positions, averaging within bill and then across bills. The edits preserved byte length, token positions and target IDs. Rotation also preserved the exact whitespace inventory. The edits changed 1.01 and 2.00 tokens per affected bill on average. They have different strengths.

| Prefix | Dot loss | Radial loss | Reduction in radial disadvantage | Lower limit by bill / by start | Positive starts |
|---|---:|---:|---:|---:|---:|
| Original | 5672.333 | 5673.608 | — | — | — |
| Replace with spaces | 5650.966 | 5665.596 | −13.355 | −14.111 / −23.424 | 1/9 |
| Rotate last token to front | 5672.506 | 5673.630 | +0.151 | +0.026 / −0.020 | 7/9 |

**Neither edit passed.** Replacing the run with spaces helped dot more, widening the gap by 14.84 in A and 11.87 in B. The gap widened by 54.34 on the first target and 9.38 on later non-whitespace targets. Rotation narrowed it by 0.18 in A and 0.12 in B. The [fixed test](CONTRAST.md) required both edits to clear 1 millinat, eight positive starts, positive effects in both samples and positive lower bounds. The 20,000 paired resamples use separate bill and start draws with a 1.25% lower tail for each of four bounds. These checks condition on the two training samples. Selection of this panel was exploratory.

## What the key geometry tells us

Radial attention subtracts half the squared key length from the dot product before scaling. At non-line-break whitespace inputs, average key lengths in layers 1 and 2 were 7.97 and 7.34 for radial versus 6.37 and 5.51 for dot. Attention entropy at those query positions was 3.42 and 3.04 nats versus 3.52 and 2.72. These averages describe different learned models. Key length alone cannot identify which keys receive attention because query alignment also enters the score. The edit changes the entire prefix computation downstream of the altered token. It does not isolate the key penalty.

## Audit and reproduction

All 432 checkpoint hashes and all 551,952 original document scores across four panels reproduced across 72 fits. Identity and unchanged edits passed at 1e−7. Independent masks reproduced the whitespace contributions and all 36 paired window comparisons. The 18 HPG L4 tasks used 1,197 GPU seconds.

Run `python analyze.py` and `python chart.py` with NumPy and Matplotlib. The [aggregate arrays](aggregate.npz) include class contributions and input statistics by sample, start, order and architecture. Input statistics then index class, layer, head and metric (key length, query entropy). Window means average over orders and index sample, start, architecture, target subset (all, first, later) and edit (original, spaces, rotation). The docs array contains two paired effects per anonymous bill averaged over all fits. No text or identifiers are included. [Intake](intake.py), [training](scale.py), [extraction](extract.py), [independent check](verify.py) and [aggregation](reduce.py) require the original vocabulary, source arrays or run outputs. The CPU fixture checks model construction.
