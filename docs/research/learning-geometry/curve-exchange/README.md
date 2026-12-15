# Strength moved loss most, but the small boundary changes were more distinctive

A model can learn **how strongly to use a bend**, **where to send its output**, or **where the bend belongs**. We rewound these parts from update 512 to 128 inside the later decoder. On familiar text, changing strength back cost the most. Yet the particular change in boundary location and angle was easier to distinguish from random changes of similar size.

![Cost of rewinding three different parts of the learned query, by sample and training variant](exchange.png)

The columns use different scales. Compare the numbers along each axis before comparing marker positions. The lower row subtracts the cost of a randomized edit matched for its effect on the query correction on training inputs. Each group shows random original, random centered, diagonal original and diagonal centered from top to bottom.

## How large was it?

The table reports the increase in loss from restoring earlier parameters, in millinats per predicted token. Ranges span four model variants. A millinat is one thousandth of a nat.

| Text | All three earlier | Strength share | Output direction share | Boundary share |
|---|---:|---:|---:|---:|
| Reuters | 0.181 to 0.363 | 0.136 to 0.274 | 0.036 to 0.084 | 0.009 to 0.013 |
| BillSum | 0.199 to 0.340 | 0.155 to 0.254 | 0.034 to 0.076 | 0.010 to 0.012 |
| Europe PMC | −0.005 to 0.007 | 0.002 to 0.014 | −0.008 to −0.006 | −0.001 to 0.001 |
| Kubernetes | −0.047 to −0.024 | −0.030 to 0.002 | −0.051 to 0.000 | −0.001 to 0.004 |

Even the largest cost of the full rewind on the primary reference means **less than 0.04% higher perplexity**. In all eight familiar comparisons the full rewind hurt on both training references, every factor had a positive share, and strength exceeded output direction in a direct test. Every order had positive mean marginal costs there. No external contrast passed. None of this compares with training a separate dot model.

## What does the control tell us?

One example uses Reuters, random perpendicular directions and original training. Rewinding everything cost 0.190 [0.100, 0.291]. Averaging the six possible orders assigned 0.139 to strength, 0.040 to output direction and 0.010 to the boundary, with rounding. Rewinding the boundary **alone** cost 0.012. Its response-matched randomized control improved loss slightly, leaving a difference of 0.014 [0.002, 0.030]. The single edit and the order average answer different questions.

We required both the parameter-matched and response-matched comparisons to favor the late model's particular change over a randomized alternative, along with positive credit. Boundary changes passed on all four Reuters variants and both centered BillSum variants. Strength passed only on the two random Reuters variants. Output direction passed on none. **No factor cleared the rule everywhere.** Counts of passes are descriptive and do not test whether one factor has greater specificity than another.

We also tried reflecting every angular displacement instead of randomizing its sign. In an exploratory observation, continuing the input line in the opposite direction from the rewind gave lower mean loss than leaving it alone in all eight familiar cells. This additional edit was not a registered superiority test. A benefit from continuing a trend would not show that the endpoint is optimal.

## How the experiment works

Each two-coordinate plane has two absolute-value features. Split each into strength (incoming length times outgoing length), unit output direction and a unit input normal with a signed offset. This avoids mistaking an arbitrary change of units for learning. Keep each feature's identity along its optimizer path. Align the sign of the input line, since flipping both its normal and offset changes no absolute values.

In both blocks simultaneously, replace selected factors and restore the late affine response on native training inputs using a full per-head linear fit with intercept. Keep the late centering term. The later block receives the actual changed state. The first 256 shuffled training windows define the fit and the next 256 give the second reference. On real text the edits can change both which side is active and the distance on the same side. The [circle study](../curve-sweep/) isolates these geometrically.

Shuffle amplitude displacements within a head while keeping strengths positive. For direction edits reflect a random subset of planes, matching angular distances and reflecting the offset displacement as well. The second control scales the randomized change to match the projected root mean square response change per block. One draw per start and block limits generalization to other randomizations. Equal response sizes on training inputs do not imply equal effects on downstream states.

All 32 bundles reproduced the saved training, checkpoint and endpoint metrics of the layer study, excluding timing. The parent stored parameter digests and window summaries, not complete logits. Restoration was exact on those metrics. Reassembled identity loss was checked within 0.000005 nats per window. We verified 25 single-L4 jobs, 15 Joel Harley and 10 SPS, totaling 1,746 GPU-seconds. Independent calculations reproduced 272 score rows and all 192 contrasts. Intervals use 100,000 paired bootstrap draws over 16 starts and source groups with 95% Bonferroni adjustment. Decisions require 13 agreeing starts. Six journals, 82 Kubernetes groups and 512 windows per familiar sample limit inference, especially where windows share text. All panels were previously examined.

[Derivation, prior work and Lean proofs](CONNECTIONS.md) · [Adjusted contrasts](gates.csv) · [Scores](metrics.csv) · [Order sensitivity](orders.csv) · [Response matching factors](geometry.csv) · [Chart code](plot.py)

CSV loss units are nats. ON, OC, PN and PC follow figure order. Bits 1, 2 and 4 of s0–s7 indicate strength, output and boundary rewinds. sB uses the second reference. sa, so and sf randomize each factor, m adds response matching, and sO and sF reflect all planes. The d and m tests compare the single rewind to the two randomized controls. Gap subtracts output credit from strength credit.
