# Did the decoder need the right earlier page?

**An unrelated page preserved the web benefit of leaving the extra read path open.** When we blocked that path, the student lost 1.6830 millinats per target compared with reading the original text. Replacing it with unrelated training text gave a 1.7261 millinat advantage over blocking. The original page trailed the replacement by 0.0431 millinats. That difference is small. It matters because it undercuts the inference that the earlier improvement came from retrieving the right evidence.

![Two intervention orders separate the effect of the attention share from the normalized information read. On web, restoring the original attention share costs 0.0414 millinats and restoring the readout costs 0.0017, for a combined cost of 0.0431.](bank-cross.png)

The graph follows the main student, trained with the blended memory teacher and unmodified earlier text. The student predicts without its teacher. The same model weights are used for all four corners.

## How the exchange works

For one head at one prediction, let V be what the head would read from the short context alone. Let a be the share of its attention on the added earlier text, and U the weighted average of the values there, normalized within that text. The combined head output is

$$
R=V+a(U-V).
$$

We take the same query and ordinary short context, then substitute an unrelated page for the earlier text. The head can now use a different share b and read a different average W. The experiment crosses the two choices. For example, using the original share and the unrelated readout gives $V+a(W-V)$. We make the exchange for every head in the final layer at each prediction, then run the actual output projection, residual updates, normalization and vocabulary prediction. The first three layers isolate the local states from the older bank.

To score the share change, restore it first with the donor readout and then separately restore it last with the original readout. Average these two improvements. Do the same for the readout. The two averages add exactly to the total change in loss. This is an accounting identity across interventions. It makes no assumption that the network is linear downstream.

## What changed?

Each gain is the loss on the comparison condition minus the loss after restoring the indicated original component, in millinats per target. Positive values favor the original text. Brackets show paired 95% intervals. Both donors are averaged within a target.

| Original vs unrelated | Attention share | Normalized readout | Total |
|---|---:|---:|---:|
| Web | −0.0414 [−0.0621, −0.0210] | −0.0017 [−0.0251, +0.0205] | −0.0431 [−0.0725, −0.0144] |
| APNIC | −0.0959 [−0.1186, −0.0744] | +0.0627 [+0.0361, +0.0898] | −0.0332 [−0.0623, −0.0037] |
| DataCite | −0.0516 [−0.1043, −0.0160] | +0.0689 [−0.0250, +0.2206] | +0.0173 [−0.0499, +0.1204] |

The original bank’s attention share made a small negative contribution on each panel. In the web comparison, the original text received 10.73% of final-layer attention on average and the unrelated text received 10.68%. Similar means can conceal different per-token allocations. The intervention swapped the share separately at every head and prediction.

### How large is this in ordinary prediction terms?

Perplexity is the exponential of the pooled mean loss across the same three seeds. Lower is better. The first three rows change only the input. The last row masks the older read path entirely.

| Input to the same student | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Original | 35.8866 | 40.6093 | 48.4875 |
| Original tokens shuffled within byte-width classes | 35.8866 | 40.6095 | 48.4845 |
| Unrelated training prefixes | 35.8851 | 40.6080 | 48.4884 |
| Read path blocked | 35.9471 | 40.6112 | 48.5158 |

A separate control trained without the extra bank also outperformed the student trained with access on all three panels. The exchange experiment isolates what the trained student uses at inference. It cannot establish that adding the path improved learning.

### A clue in which words changed

Divide predictions according to whether the next token appeared anywhere in the original extra text. This is a label-dependent scoring split. The student never receives that indicator. The table reports the readout component per target within each stratum.

| Panel | Token present | Token absent |
|---|---:|---:|
| Web | +0.0687 [+0.0405, +0.0968] | −0.1181 [−0.1807, −0.0550] |
| APNIC | +0.2019 [+0.1441, +0.2615] | −0.1597 [−0.2340, −0.0862] |
| DataCite | +0.1080 [−0.0301, +0.3344] | +0.0029 [−0.0700, +0.0698] |

On web and APNIC, the correct readout helped on repeats and hurt elsewhere. DataCite was less conclusive. This pattern is compatible with a bias toward repetition. It leaves open the roles of topical similarity, frequent tokens and differences in how the donors were drawn.

## Decisions and limits

* The original page had to gain at least 0.1 millinats per web target in every seed, with a positive paired lower bound, a positive result for each donor separately on web and positive publisher means. **This failed.** Web gains were −0.0619, −0.0119 and −0.0556 by seed. The two donor comparisons were −0.0345 and −0.0517.
* The path and dominance claims required an overall pass. Neither advanced. The [short derivation](BANK_EXCHANGE_MATH.md) explains the additional checks on the two orders of restoration.
* A teaching-specific effect would also have required the blend’s original-over-donor gain to exceed those of the self-distilled control and the blend trained on shuffled input. On web those differences were −0.0007 [−0.0015, +0.0002] and approximately zero [−0.0003, +0.0003]. Neither satisfied the rule.

All twelve fixed students came from three seeds, two teachers and two training orders. Self used a frozen short-context decoder. Blend used the equal probability mixture of two memory readers. Both used 75% weight on observed next-token loss and 25% on the teacher. We replayed 32 updates on 31,081 targets in 32 previously opened Public Domain Review articles. Every decoder and Adam state matched at initialization, update 8 and update 32. Training objectives and all earlier grouped scores replayed exactly. The largest reconstructed endpoint error per target within any group was below 4.7 × 10⁻⁸ nats.

For each prefix, the two donor sources came from different training articles. A fixed hash of the original older tokens selected the donor windows before consulting target labels. The first N tokens from each donor prefix filled exactly N recipient slots. The position grid and short context stayed fixed. This preserves token count but can change token histograms, byte spacing and topic. The experiment estimates the effect of these particular donors. A different random text distribution could give different results.

Intervals use 24,000 paired draws of 64 web hosts (53,999 targets), 44 APNIC dates (68,510) or 31 DataCite dates (36,896), with PCG64 seed 731952 restarted for each panel. Each draw preserves arm, donor and seed pairing and weights by target count. Intervals are unadjusted and conditional on the fits and donors. The evaluation panels were previously examined. This study concerns one extra read path over roughly 512 older bytes in a small decoder.

[Aggregate scores](CROSS.safe.json) · [Arithmetic and decision checks](cross_analysis.py) · [Plot source](plot_cross.py)

Run `python cross_analysis.py` to check the published calculations and `python plot_cross.py` with NumPy and Matplotlib to redraw the figure. Recreating bootstrap intervals requires private grouped records. In the aggregate, half denotes the blended teacher. The training suffix identifies original or shuffled training order.
