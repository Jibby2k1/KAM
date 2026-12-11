# Metadata, dot and SiLU address features at fixed learned capacity

The same copy reader learned six address coefficients per arm. One
arm mixed explicit copy metadata such as frequency, lag and the
native decoder score. The other two mixed six cosine scores from
fixed projections of pooled token embeddings. Applying SiLU before
normalization was the only feature change between those two arms.
All readers kept the same copy support, bounded mass allocation,
value path and head architecture. They began at identical predictions,
shared a paired fit stream and trained for 512 updates from each of
three checkpoints on HiPerGator outside Bala. The address projections
were frozen and the common downstream decoder and support head could
learn. The comparison controls the size of the fitted address head.
The metadata and cosine heads receive different observables.

## Equal exposure on archived development

The six cells per seed received 1,048,576 target bytes each. Each
endpoint was evaluated on the same 220,621 archived development
targets from 256 hosts. Positive log-loss gains favor the first arm
in a contrast. Intervals are 95% paired host bootstrap intervals.

| Address comparison | Ordinary objective | Uniform native credit |
|---|---:|---:|
| Metadata relative to dot | +4.617 [4.347, 4.897] | +4.580 [4.316, 4.852] |
| SiLU relative to dot | −0.001 [−0.001, 0.000] | −0.001 [−0.001, 0.000] |

Gains are millinats per target with memory on. With the ordinary
objective, perplexity is 27.5223 for metadata, 27.6496 for dot and
27.6497 for SiLU. The conditional-token contribution to the metadata
gain is +3.580 out of +4.617. Without memory, metadata trails dot by
0.841 millinats. The near tie between SiLU and dot holds under
both training objectives. This is an archived development
comparison of fixed-projection features. Transfer on a new publisher
and performance with trainable query and key projections remain open.

## Why the nonlinear arm was close to dot

On a separate 32-host monitor replay of the starting embeddings,
the 99th percentile of absolute projected coordinates is 0.031–0.035
across the three seeds. At that scale, SiLU resembles its first-order
term, one-half times the input, and normalization removes that leading
constant factor. Each paired dot and SiLU feature has a correlation
above 0.99990. Inside the classes where the copy receiver can
redistribute mass, the fitted score difference measured on these
starting embeddings is only 1.1–1.4% of the RMS dot score.

Multiplying the frozen query and key preactivations by five before
SiLU makes the score gap about five times larger in this diagnostic.
Ordinary normalized dot is invariant to that positive scaling of its
inputs. The probe changes feature geometry. The effects of training
at a different scale remain unmeasured.

![Metadata beats the fixed cosine features in every arm. SiLU differs more from cosine when the frozen inputs are enlarged.](../demo/matched-reader-geometry.png)

[Matched paired estimates and per-seed receipts](MATCHED_ADDRESS_RESULTS.json) · [Activation scale measurements](MATCHED_ADDRESS_ACTIVATION_SCALE.json) · [Worked ray example and Lean proof](LEARNING_GEOMETRY_FIXTURES.md)

### A normalization bound

For a coordinate with $|x|\leq\varepsilon$, Lean verifies
$|2\operatorname{SiLU}(x)-x|\leq (e^\varepsilon-1)|x|$.
Therefore, if every coordinate of a vector lies in that range, the
same relative error bound holds in Euclidean norm. Lean also verifies
that normalizing a nonzero reference vector and a nonzero perturbed
vector changes their direction by at most twice the relative norm
of the perturbation. The factor of one-half in SiLU cancels under
positive rescaling. Applying the direction bound to the query and
key bounds the change in their cosine score. The bound uses a
uniform coordinate bound, while the preceding percentile describes
the measured input distribution.

[SiLU coordinate proof](SiLUSmallInput.lean) · [Existing normalization proof](NormalizationStability.lean) · [SiLU axiom audit](silu-small-input-axioms.txt)
