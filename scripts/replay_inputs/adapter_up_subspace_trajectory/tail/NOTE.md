# Worst-direction geometry of archived adapter up spans

The exact public receipt from CPU job 54243071 already contains each minimum principal cosine. Its 672 pair rows suffice to compute the worst subspace difference. The projector gap at block 16, update 256 is **0.191–0.228** across the three matched linear–SiLU pairs, despite their **0.986083** mean affinity. Their individual largest angles are about **11.0°–13.2°**. A unit vector from one measured span retains at least **94.7% squared norm** under orthogonal projection into the paired span at this block and update. This guarantee applies to the nominal up-weight column ranges. The same within-fit comparison over training from 64 to 256 has operator gap **0.935–0.948**. The relative stability of paired maps and large change over training are compatible. [Public archived result](https://github.com/Jibby2k1/KAM/blob/9e2b80a7/scripts/replay_inputs/adapter_up_subspace_trajectory/RESULT.md)

| One-based block | Matched map mean gap at update 64 | Mean gap at 256 | Max gap at 256 | SiLU minus linear mean gap for 64→256 |
| --- | ---: | ---: | ---: | ---: |
| 8 | .1206 | .1790 | .2406 | −.000491 |
| 16 | .1658 | .2141 | .2282 | −.000650 |
| 24 | .1829 | .1935 | .2021 | +.000171 |
| 32 | .2137 | .2816 | .3252 | −.003397 |

These are descriptive paired summaries of three fixed seeds from stored weights. Every same-map cross-seed pair at update 256 has worst gap above **.99995**. The largest stored-to-BF16-recast gap is **.04365**, and the computation treats these as ideal FP64 orthogonal projectors onto the two represented weight spaces. No inference intervals, model output or causal changes are added.

## What the numbers imply

Let equal-rank orthogonal projectors be \(P,Q\), rank \(r\), and let their maximum principal angle be \(\theta_{\max}\). Subspace affinity is \(A=\frac1r\sum_i\cos^2\theta_i\). The operator distance is \(\delta=\lVert P-Q\rVert_2=\sin\theta_{\max}\), also the largest relative loss from projecting a vector in either span onto the other. Thus \(\sqrt{1-A}\leq\delta\leq\sqrt{\min(1,r(1-A))}\). Both limits are attainable at this ambient dimension. Equal angles attain the lower limit. Concentrate the squared sine sum into one angle up to 1 and distribute any remainder among other angles to attain the upper. A single rank-64 pair with affinity .98608 can therefore have worst gap as large as .944, or about 70.7°. The published block mean combines three different pair affinities. The smaller observed bound instead follows from their actual minimum cosines.

For any fixed linear covector \(g\) and \(v\in\mathrm{range}(P)\), transporting \(v\) by orthogonal projection gives
\[
 |g^\mathsf{T}(v-Qv)|\leq \lVert (I-Q)g\rVert_2\,\lVert(I-Q)v\rVert_2
 \leq \delta\lVert (I-Q)g\rVert_2\,\lVert v\rVert_2.
\]
A sufficiently large original absolute score margin preserves sign under this particular projected write and a fixed baseline and readout. An unknown covector may point along the worst missed direction. Identical spans alone even permit two actual writes \(v\) and \(-v\), and hence opposite scores. A network score can involve different readout covectors, reachable inner inputs and nonlinear effects. No inference about answer changes, direction alignment of the issued writes, or which direction a score uses follows from the nominal geometry. Native covector or causally matched transport evidence would address a distinct question.

## Reproduce the calculation

Run under Python 3.11 or newer. This first form authenticates the parent receipt and opens no checkpoint.

```sh
python -B audit_subspace_tail.py --receipt "$PARENT_SAFE_RECEIPT" --out "$FRESH_SAFE_PATH"
```

More detailed principal tails are a descriptive follow-up. They add the fraction of squared subspace loss apportioned to the worst 1, 4 or 8 directions and the count crossing fixed descriptive gap levels .10, .25, .50, .75 and .90. Two directional operator fractions measure \(\lVert (I-Q)W_P\rVert_2/\lVert W_P\rVert_2\) and its reciprocal comparison. These depend on the actual up-weight amplitude relative to the archived Euclidean inner coordinates. They offer a narrower question than the unrestricted subspace gap, with no assumption about which coefficients the adapter uses. Both orientations reconcile the largest sine with an independently calculated residual Gram eigenvalue, and public cosine and affinity must replay. Treat angles with tolerance-sized total loss as having undefined concentration.

```sh
export PYTHONPATH="$OLD_SUBSPACE_DIR:$OLD_OPERATOR_SOURCE_DIR:$OLD_FIT_LAYOUT_SOURCE_DIR"
python -BWerror fixture_audit_subspace_tail.py
python -B audit_subspace_tail.py --receipt "$PARENT_SAFE_RECEIPT" \
  --work "$ORIGINAL_FIT_ROOT" --fit-authority "$ORIGINAL_FIT_AUTHORITY" \
  --protocol "$OLD_SUBSPACE_DIR/PROTOCOL.md" --out "$FRESH_SAFE_PATH"
```

The optional second mode reads only the same 24 checkpoint files and original admissions under the exact original CPU protocol. The weights, bases, null vectors, logits, score directions and source records never appear in the output. This mode was exercised with generated tensors. No actual archived checkpoint has been reopened for this follow-up.
