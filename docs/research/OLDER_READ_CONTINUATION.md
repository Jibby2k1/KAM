# Learning to use four older keys

After ordinary next-token training with restricted memory, the
decoder became dependent on the older tokens it could read.
Removing those reads hurt prediction on four of five held
sources. Training a separate model with recent context alone
gave similar or lower source-level loss than the dynamic linear
reader. The matched signed gate gave no confirmed held advantage
over the linear gate.

| Held source | Trained dense | Trained recent-only | Trained static four | Trained linear four | Trained signed four |
| --- | ---: | ---: | ---: | ---: | ---: |
| US federal | 2.43519 | 2.43618 | 2.43635 | 2.43723 | 2.43576 |
| UK government | 2.53324 | 2.53488 | 2.53436 | 2.53529 | 2.53440 |
| Books | 3.50953 | 3.48037 | 3.47929 | 3.48819 | 3.49082 |
| Encyclopedia | 2.56977 | 2.57337 | 2.57305 | 2.57402 | 2.57326 |
| UKRI | 2.20499 | 2.20589 | 2.20652 | 2.20759 | 2.20599 |

Numbers are bits per byte, with lower better. The linear four
point estimate is higher than those of recent-only and static
four on all five panels. Simultaneous paired intervals for
those ten contrasts cross zero. The signed-minus-linear gains
in bits per byte are below, with positive gains favoring signed.

| Held source | Signed gain | Simultaneous 95% interval |
| --- | ---: | ---: |
| US federal | +0.00146 | [−0.00233, +0.00526] |
| UK government | +0.00088 | [−0.00291, +0.00468] |
| Books | −0.00263 | [−0.00643, +0.00117] |
| Encyclopedia | +0.00076 | [−0.00304, +0.00456] |
| UKRI | +0.00161 | [−0.00219, +0.00541] |

The trained linear reader also misses the prespecified dense
noninferiority criterion of 0.005 bits per byte. On books it
beats dense by **0.02134 [0.00145, 0.04123]** bits per byte.
The static and recent-only book point estimates are lower than
both of those arms. [All paired intervals and budget curves](older-read-held.json)

## One decoder can learn to depend on its memory

Take the trained linear reader and change only which older keys
it can read at evaluation. Four keys versus zero improve
prediction by **0.02476–0.03005 bits per byte** on four sources.
Each of the three paired seeds moves in the same direction on
each of those sources. For books, four keys worsen the mean by
**0.01180 bits per byte**. Giving the same book checkpoints
eight older keys makes the mean loss worse still, for both
dynamic readers.

The ablation is a causal test of whether the trained model
uses older context under its learned weights. Comparing
separately trained readers answers whether access helped the
model attain better loss than it could achieve without that
access. These results give different answers. The book effect
also shows that increasing access at evaluation can shift the
behavior of a reader trained at a smaller budget.

![Development loss, loss under removal of older reads, and route turnover by layer and head](../demo/older-read-training.png)

![Held next-token loss when the number of allowed older keys changes at a fixed checkpoint](../demo/older-read-budgets.png)

## Matched continuation and fixed panels

The 15 fits share three seed checkpoints of one 192-wide
four-layer decoder. Each checkpoint starts at the same recovered
AdamW age of 8,192 updates, and every arm then trains the
whole decoder for 1,024 updates on the same per-seed stream,
with 2,097,152 target bytes per arm. The trainable linear and
signed maps each add 768 gains and start at exactly matched
predictions and selected older keys. The other arms supply dense
attention, protected first key plus the most recent 96 positions,
and that same protected set with the four earliest eligible
older content positions. The two trainable dynamic readers score
and select four older content keys for every query and head.

The five frozen panels each contain 256 windows. US federal,
UK government, books, and encyclopedia each use 32 independent
source groups. UKRI uses 64 articles. The intake checks verify
the data seals and no matching hash or group ID with the fitting
or development tapes. The panels were used in earlier model
studies and were sealed before these new fits. The 20,000-draw
paired bootstrap resamples seeds and documents and constructs
simultaneous intervals within each prespecified family.

HPG artifact and exposure audit 55187510, held intake audit
55188402, training arrays 55188217 and 55188475, held array
55188476, and aggregation 55188832. The repair array fixes a
diagnostic-only broadcast error in the recent and static
controls and preserves the successful fits. This matched-exposure
test materializes dense scores before the mask. It measures
prediction quality and learning behavior. The four-key budget
does not establish an implementation speedup.

[Signed rank geometry and information identities](RETRIEVAL_INFORMATION.md)

## Separating which keys survive from how they are weighted

At fixed trained weights, independently reverting the learned
gain for ranking or for weighting changes development loss by
only a few millionths of a bit per byte on average. Reverting
both gives final joint gains of +0.000004 for the linear rule and
−0.000009 for the signed rule when using the learned gain rather
than the zero-gain reference. The layer/head route-change rates
on the common probe average 0.22–3.42% in the linear condition
and 0.22–2.38% in the signed condition. Zero-gain and stock checks
pass. These interventions test the explicit gain on top of the
current learned query and key projections. [Paired crossover](older-read-crossover.json)

Restoring both final-layer Q/K projections to their initial values
on the same trained upstream activations costs **0.00050–0.00160
bits per byte** relative to a displacement-norm-matched rotated
sham in all six fits on development. It changes the selected
older set on **48–55%** of probe queries averaged over heads.
The matched sham changes **26–33%**. Values and the attention
read budget stay fixed in each comparison. This intervention
finds predictive changes in the joint projections at the final
layer, where the extra score gain itself produced almost no
change. The single-projection effects vary more by seed.
[Restoration and matched shams](older-read-projections.json)
