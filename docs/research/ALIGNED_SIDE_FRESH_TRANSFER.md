# Does input-side alignment transfer to new publishers?

The input-alignment gain cleared its training-side screen on web text and
congressional reports. We tested the same four trained configurations on two
new roles. Input alignment missed the prespecified two-source transfer rule
and the input-only configuration missed its separate advancement rule.

| Source | Scored bytes | Average input-alignment gain | Input-only gain over random | Input-only excess loss vs. joint |
| --- | ---: | ---: | ---: | ---: |
| RFC technical text | 65,536 | +0.00550 [−0.02720, +0.02929] | −0.01021 [−0.03637, +0.00976] | +0.01661 [+0.00277, +0.04080] |
| Supreme Court opinions | 65,528 | +0.01699 [+0.00438, +0.02643] | +0.01122 [−0.00027, +0.02225] | +0.01981 [+0.00500, +0.03298] |

Numbers are bits per scored byte with simultaneous 95% intervals. Positive
gain favors input alignment. Positive excess loss favors aligning both
embedding sides. The court estimate exceeds zero, with a lower endpoint
of 0.00438, short of the locked 0.005 practical margin. The RFC interval
includes both a gain and a loss. Joint alignment has lower point loss than
either single-side choice on both sources. The fully untied reference has
the lowest point loss on both.

![Paired input-alignment estimates on technical and legal text](../demo/aligned-side-fresh.png)

The source inventory used official RFC Editor 2025 publications and October
Term 2025 U.S. Supreme Court opinions. Candidate IDs were frozen before
downloading text. Each role contributed eight windows from each of 32
documents. Training and earlier evaluation text, including archived court
opinions, was screened for exact normalized 64-byte spans. The RFC
extraction retains some structured technical material. Some PDF-extracted
court words lose ligatures. The effects apply to this fixed extraction
and the same three paired seeds at 2,048 updates. HPG job 55038403 completed
and the independent contrast-first aggregation reproduced all six
estimates and interval endpoints.
[Aggregate scores](aligned-side-fresh-aggregate.json)

Publisher indexes include the [RFC Editor](https://www.rfc-editor.org/rfc-index.xml) · [Supreme Court](https://www.supremecourt.gov/opinions/slipopinion/25)
