# Exchange components of the broader-data checkpoint

The broader-data model improves development loss by 0.00957 bits
per byte. Exchanging only one component into the replay checkpoint
increases prediction loss on all seven already evaluated roles.
The mixed checkpoints depend on how their components are combined.

| Component transplanted alone | Development gain | Gain with norm-matched sign scramble |
| --- | ---: | ---: |
| Effective input table | −0.03963 | −0.01470 |
| Decoder and final normalization | −0.03880 | −0.05252 |
| Effective output table | −0.02815 | −0.02422 |

Positive values mean lower loss. The decoder's average contribution over
six insertion orders is +0.00529 bits per byte, the largest point
estimate on development. All 21 simultaneous component intervals
include zero across the seven roles. The sum of these credits is
the intact-checkpoint gain, an exact decomposition checked in Lean.
On development it exceeds the sum of the three single-transfer gains
by 0.11616 bits per byte. The pairwise interaction contributions are
+0.05603 for input–decoder, +0.02764 for input–output, and
+0.03147 for decoder–output. The three-way contribution is +0.00101.

![Input, decoder and output contributions averaged over insertion orders](../demo/data-breadth-components.png)

The design holds each recipient's uncrossed components fixed. It temporarily
separates tied input and output weights into their effective tables.
A component can lose usefulness when paired with states that evolved
under different training examples. The replay measures portability
in the stored coordinate systems. It leaves open whether a learned
boundary map can recover the lost performance. The three GPU seed
pairs share starting weights and architecture. Both intact corners
reproduce the previous loss scores. The 21 simultaneous intervals
were independently recomputed from the closed-form credit.
HPG job 55041559 completed. [Lean credit identity](ComponentCredit.lean) · [Axiom audit](ComponentCredit.audit) · [Aggregate replay](data-breadth-components-aggregate.json)
