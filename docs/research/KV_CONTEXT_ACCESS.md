# Where does the decoder use the 64 older tokens?

The frozen 320-token model improves next-token predictions over its
256-token counterpart. A learned compact state, a query-conditioned
product read, and eight individually addressable records failed to
recover that gain. We traced the existing decoder to find out how
the longer model uses the older tokens. Keeping the first older
key available eliminates 98–99% of the large early-only loss
penalty. Useful older content still accounts for distinct gains.
[Earlier read experiments](KV_QUERY_READ.md)

## Which layers need access?

Replay the same 320 observed tokens at their original positions.
Divide the 24 decoder blocks into early, middle, and late groups of
eight. In each intervention, a recent query can read older keys only
in the selected blocks. Other causal access remains available. Compare
opening one group from an otherwise blocked model with closing that
group in the fully open model. Swap out the 64 older tokens for a
prefix from another report or host as a matched control. Score
ordinary full-vocabulary next-token loss over 128 fixed positions.
Bootstrap entire hosts or reports and adjust intervals across the
three group comparisons.

Float32 replay minimizes arithmetic differences from changing the
mask. Across the three held panels, all-access replay matches the
native longer model exactly. The largest individual no-access logit
difference from the native short model stays below 0.001, with an
absolute mean next-token loss difference below 0.00001 per batch.
Replacing blocked old tokens has zero effect in the checked batches.

## Layer results

Positive values are lower next-token loss, in millinats per token,
with group-resampled intervals. Bands use 98.33% marginal intervals
for the three planned comparisons.

| Open layers | Held web | New Zealand | USDA |
| --- | ---: | ---: | ---: |
| All 24 | +31.09 [24.19, 38.68] | +63.03 [47.84, 81.03] | +50.39 [35.50, 67.15] |
| Early eight | −3,068.62 [−3,228.37, −2,914.25] | −2,397.05 [−2,546.70, −2,266.61] | −2,170.95 [−2,390.00, −1,926.39] |
| Middle eight | +5.00 [0.61, 9.66] | +19.45 [12.49, 27.67] | +14.21 [4.56, 24.84] |
| Late eight | +4.43 [0.49, 8.47] | +15.08 [6.35, 28.21] | +10.58 [3.37, 18.81] |

Middle-only and late-only beat the matched swapped prefix on all
three held sources. Closing either band in the fully open model
costs much more than opening it alone recovers. Closing the middle
band costs 1.38–2.03 nats per token. Closing late costs 0.75–1.53.
In the short candidate set, middle-only effects have a cosine of
0.46–0.58 with the full correction, versus 0.18–0.37 for late-only.
Early-only effects have 6–9 times the full correction's RMS size
and almost perpendicular directions. This asymmetry motivated a
separate positional-key control.

The all-access gain is higher on predictions that repeat a token
from the older prefix. Predictions whose token does not occur
in the older prefix still gain 12.53, 18.56, and 20.41 millinats
per token, with 95% paired intervals above zero.
[Layer effects and matched shams](kv-context-layer-access.json)

## Which positions need access?

For each of eight fixed predictions per window, allow the old keys
at either its scored query or the other recent queries, or both.
The first condition permits a direct read at the scored position
while blocking older information from entering other recent
positions. The second lets older context reach the scored position
through other recent-token representations. Matching intervention
length and positions keeps the attention mask as the causal change.

Lean verifies that every causal path from old to recent text enters
the recent region either at the scored position or earlier, and
that blocking all old-to-recent edges excludes every such path.
It also proves that the first older position cannot relay content
from later positions in a causal decoder.
This is a statement about graph connectivity. The empirical
interaction measures whether the resulting loss changes add linearly
under the two interventions. [Lean proof](ContextAccessPaths.lean) ·
[Axiom audit](ContextAccessPaths.audit)

## Causal pathways in the native decoder

We evaluate 1,440 web positions and 512 positions on each other
source. All three reference conditions match the layer-screen
scores exactly at these positions. Gains below compare with no
access, in millinats per token, with paired 95% intervals.

| Recent rows that can read old keys | Held web | New Zealand | USDA | UK National Audit Office |
| --- | ---: | ---: | ---: | ---: |
| Both paths | +24.20 [7.55, 41.48] | +38.88 [10.26, 70.81] | +68.34 [28.73, 109.90] | +62.63 [11.64, 115.44] |
| Scored query only | +15.30 [4.69, 26.49] | −6.74 [−25.38, 11.79] | +20.10 [−8.03, 50.71] | +15.84 [−4.30, 36.98] |
| Other recent queries only | −2,598.88 [−2,951.69, −2,267.76] | −1,411.05 [−1,941.70, −935.43] | −1,637.38 [−2,117.48, −1,202.77] | −1,714.47 [−2,089.41, −1,354.38] |

The scored-query-only intervention beats its swapped-history
control on all four sources. Opening access at the other recent
queries gives an additional 45.62 [18.11, 73.76], 48.24 [25.72,
69.72], and 46.79 [6.35, 85.78] on New Zealand, USDA and UK,
respectively, once the scored query has access. The web difference
is +8.90 [−4.26, 21.71]. Closing the scored-query path and opening
only the other queries has a very different effect. Changing an
attention mask can move a model outside the conditions it was
trained on, so the large interaction measures the effect of
these masks. It motivates keeping the first old key visible in
both arms of a follow-up content-path comparison.
[Row interventions and matched shams](kv-context-query-paths.json)

![Layer sufficiency, layer necessity, and paired query-path effects](../demo/kv-context-access.png)

The horizontal scales are symmetric logarithmic to show the small
gains and the larger loss increases on the same axes.

## One positional key prevents the largest failures

In a matched follow-up, keep a single old key visible in every
otherwise closed layer. Compare old positions 0, 1, 31 and 63.
The first position outperforms each equally sized control on every
source. This is a separate intervention prompted by the large
effects in the original sweep.

| Early-only access | Held web | New Zealand | USDA |
| --- | ---: | ---: | ---: |
| Loss penalty versus full access, before rescue | 3,099.72 | 2,460.08 | 2,221.34 |
| Loss penalty versus full access, with first-key rescue | 23.16 [16.90, 30.14] | 46.68 [32.56, 62.65] | 38.08 [25.80, 50.28] |
| Gain over no access, with first-key rescue | 7.93 [5.39, 10.67] | 16.35 [12.56, 20.24] | 12.31 [7.16, 19.32] |

Units are millinats per token. Keeping the first key removes
**99.3%, 98.1%, and 98.3%** of the early-only penalties, respectively.
It also rescues the middle and late exclusion tests. A different
symbol at the first position gives an unresolved change in loss
under early rescue on each source. The first key alone supplies
no confirmed prediction gain relative to the short model.
[Equal-cardinality controls and symbol exchange](kv-context-first-key.json)

A separate trace on 134 calibration hosts and 17,920 positions
shows how attention moves between the original first key and the
first recent key. With full access, mean attention mass at the first
old key is **54.3%** in middle layers and **57.5%** in late layers.
With no old access, the first recent key takes **55.1%** and
**58.3%**. Under early-only access the first recent key takes
just **0.16%** and **0.07%** in the closed layers. Reopening the
first old key restores its mass to **54.9%** and **58.2%**.
The first old key receives more than half the average attention
in 161 of 256 middle-layer head positions and 174 of 256 late-layer
head positions with full access. This pattern is distributed across
many heads in this checkpoint.
[Calibration attention mass by layer and head](kv-context-head-mass.json)

![Per-head attention on the first available key with full, blocked, early-only, and rescued access](../demo/kv-context-first-key.png)

## Content pathways with the first key protected

Keep key 0 and its symbol unchanged in every branch. Repeat the
same row interventions on the remaining 63 older tokens and score
the same eight positions. When only the first key is visible,
swapping positions 1–63 has zero effect in the checked batches.
Gains below compare with the first-key-only reference and have
paired 95% intervals.

| Access to positions 1–63 | Held web | New Zealand | USDA |
| --- | ---: | ---: | ---: |
| Both paths | +31.71 [10.46, 54.62] | +40.75 [10.63, 75.05] | +68.17 [25.69, 114.56] |
| Scored query only | +19.32 [8.34, 31.47] | +14.11 [2.70, 26.63] | +29.18 [4.81, 56.76] |
| Other recent queries only | −175.33 [−253.19, −106.36] | −90.57 [−176.09, −8.09] | −87.58 [−166.43, −17.78] |
| Add other recent queries once the scored query has access | +12.39 [−1.42, 26.78] | +26.64 [0.07, 54.52] | +38.99 [13.91, 65.65] |

The large other-recent-only penalty shrinks by **93–95%** after
protecting the first key. A smaller interaction remains. Direct
access improves against the first-key-only reference on all
three sources. It also beats the matched old-content swap on web
and New Zealand, with an unresolved USDA contrast. Both paths
together beat the matched swap on all three. These were
follow-up controls after seeing the original mask asymmetry.
[Protected query-row results](kv-context-protected-paths.json)

## Independent publisher check

The UK National Audit Office tape is independently sourced and
untouched by fitting or selection for this study. It comes from
an earlier project experiment and has 16 report groups and 8,192
forecast positions. Its source lock uses the same frozen
checkpoint and exact token-span overlap audit. Without changing
layers, offsets or thresholds, middle-only and late-only gain
13.02 [4.49, 21.69] and 9.47 [2.18, 16.74], respectively. Both
beat the cross-report replacement. Early-only loses 2.58 nats
per token. The scored-query path also beats its matched swap
on this source by 31.98 [9.88, 55.96] millinats per token.
[UK aggregate](kv-context-nao-replication.json)

With the first key protected, the UK tape also replicates the
benefit of direct access to positions 1–63. The scored query
alone gains **26.36 [2.40, 52.54]** over the first-key-only
reference. Given that direct access, other recent queries add
**39.99 [3.50, 78.38]**. Both paths together beat the matched old
content swap by **65.48 [24.29, 107.42]** millinats per token.
This follow-up holds the first key's symbol and visibility fixed
across histories. [Protected UK aggregate](kv-context-protected-nao.json)

## Reproduction record

HiPerGator calibration fixture 55176765 checks both reference
endpoints and the blocked-prefix swap. Jobs 55177227 and 55177316
capture and summarize the frozen layer sweep. Jobs 55177239
and 55177317 do the same for the query-row interventions.
Job 55177681 runs the UK replication. Jobs 55177763 and 55178093
measure first-key rescue. Job 55178072 measures calibration head
attention. Jobs 55178200 and 55178617 render the two figures. Lean
4.23.0 verifies all five path results with warnings treated as errors.
Jobs 55178138 and 55178177 capture and score the protected paths.
Job 55179261 replicates that comparison on the UK tape.

[Layer and query mask code](../../scripts/replay_inputs/kv_context_access/layer_access_rows.py) · [First-key mask code](../../scripts/replay_inputs/kv_context_access/key_access.py)
