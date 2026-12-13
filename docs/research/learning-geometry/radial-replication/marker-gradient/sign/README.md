# The reader learned the gradient direction before we could guarantee it

**For updates 513–2,048, both readers agreed in sign with the centered exact gradient on all 27,648 batches each.** The supervised reader recovered a mean 99.6% of the projection onto the exact direction, compared with 33.1% for the detached reader. The squared-error bound guaranteed the sign on every supervised batch during that period and on zero detached batches.

![Projection, sign agreement, certified fractions and vector length](certificate.png)

This is a local calculation. Both decoders received the exact marker throughout training. We asked how their readers’ probabilities would weight the same incoming gradients. We did not substitute these probabilities to compute the forward pass. A larger projection measures better reconstruction of one component of a gradient. It does not mean better language modeling. In the [paired timing study](../README.md) the supervised models depended less on the explicit vector under removal.

## Counts across training

Each row pools nine starts of each architecture. The times are fixed before scoring. Training batches from a single fit are dependent. These are descriptive counts, not independent tests. A shift assigns each window the probabilities from the previous window in a circular roll within a batch. It retains the positional order within each window.

| Reader | Updates | Batches | Nonpositive | Nonpositive after shift | Guaranteed by squared error | Guaranteed by log loss |
|---|---:|---:|---:|---:|---:|---:|
| Supervised | 1–32 | 576 | 52 | 193 | 0 | 0 |
| Supervised | 33–128 | 1,728 | 0 | 728 | 0 | 0 |
| Supervised | 129–256 | 2,304 | 0 | 860 | 591 | 11 |
| Supervised | 257–512 | 4,608 | 0 | 1,903 | 4,602 | 3,491 |
| Supervised | 513–2,048 | 27,648 | 0 | 10,803 | 27,648 | 27,595 |
| Detached | 1–32 | 576 | 143 | 253 | 0 | 0 |
| Detached | 33–128 | 1,728 | 91 | 869 | 0 | 0 |
| Detached | 129–256 | 2,304 | 0 | 1,007 | 0 | 0 |
| Detached | 257–512 | 4,608 | 0 | 2,076 | 0 | 0 |
| Detached | 513–2,048 | 27,648 | 0 | 12,268 | 0 | 0 |

The shifted mean projections in the final period were only 0.027–0.029 under supervision and 0.008–0.009 with the detached reader. The late signal depends on matching predictions to positions. The control preserves positional regularities, so its expected sign need not be exactly balanced.

[Protocol](PLAN.md) · [All periods by start](periods.csv) · [Sixteen-step curves](curves.csv) · [Verification](verify.log). All 36 training and evaluation records matched the earlier fits. Double-precision calculations checked the bound on each batch and sign classifications agreed when reconstructed with the stored single-precision reader losses. Numerical checks are distinct from formal verification over the reals.

## Why remove the mean?

Think of a shared vector added to the decoder at every marked position. Two different forces can train it. One changes all positions together. The other distinguishes the marked positions. A gate that is constant across a batch supplies only the first force. It can have a large projection on the full gradient even though it cannot distinguish any two positions.

For a fixed batch, let $g_i$ be the loss gradient arriving at the addition site for position $i$, including effects on later tokens. A detached scalar gate $p_i$ gives the offset gradient

$$
G(p)=\sum_i p_i g_i = \bar p\sum_i g_i + \sum_i(p_i-\bar p)g_i.
$$

Centering removes the first term. Put $a_i$ equal to the actual marker. Our reference direction is $C=G(a-\bar a)$. Define $u_i=g_i^T C$ and $S=C^T C$. For $S>0$ measure the signed projection

$$
R=\frac{\sum_i (p_i-\bar p)u_i}{S}.
$$

An exact reader gives one. A constant reader gives zero. A negative result means the marker-specific part points against the reference. A ratio of one only guarantees agreement along this one direction. Perpendicular motion can still differ.

## When must the sign agree?

Subtracting the same constant from every $u_i$ leaves the numerator unchanged. Subtract the exact projection, use this identity, and apply Cauchy–Schwarz.

$$
S(R-1)=\sum_i (p_i-a_i)(u_i-\bar u),\qquad
|R-1| \le \frac{\sqrt{\sum_i(p_i-a_i)^2}\sqrt{\sum_i(u_i-\bar u)^2}}{S}.
$$

If the right side is less than one, $R$ must be positive. If the right side is larger, the test is inconclusive. A reader with small squared error can still lack a guarantee when the true signal is weak or a few positions have unusually large gradients.

A second test uses the reader’s binary log loss. Let $q_i$ be the probability given to the correct class. Then $(p_i-a_i)^2=(1-q_i)^2\le -\log(q_i)/2$. Replacing the sum of squared errors by half the total log loss gives a looser guarantee. The log is natural. This is the reader loss, distinct from the decoder's token loss.

[Centered.lean](Centered.lean) verifies the split, centering identity, squared bound and positive sign implication for finite real sums. [Binary.lean](Binary.lean) verifies the scalar log inequality using tangent bounds on three probability ranges. The proofs take directional scores as inputs. They do not formalize autograd, the training run, floating-point arithmetic, or Adam. [Centered audit](audit.log) · [Binary audit](binary.log). Both used Lean 4.23.0 with Mathlib and warnings treated as errors.

## What the experiment measures

Both schedules train with the **true** bit. We evaluate the predicted gate on the incoming gradients from those actual states. Holding gradients fixed isolates a local contribution. Replacing the gate in the forward pass would change the states and could change those incoming gradients. This calculation cannot predict the full effect of retraining.

## Is the squared error guarantee sharp?

Write $v_i=u_i-\bar u$ and $e_i=p_i-a_i$. The boundary of zero projection is the hyperplane $S+e^T v=0$. Its closest point to the origin has error vector

$$
e_*=-\frac{S}{\|v\|^2}v.
$$

Its squared length is $S^2/\|v\|^2$. This is exactly the threshold in the sign guarantee. Any smaller error must preserve the sign. The boundary example also has zero mean error because the directional scores were centered.

[Margin.lean](Margin.lean) proves the minimum, its attainment and zero-mean property for real errors and a nonzero direction. [Axiom audit](margin.log). For actual probabilities, adding this vector to the true bits can leave the unit interval. In that case the bound remains sufficient and a stronger guarantee may be possible. The sharpness claim applies to unrestricted real errors.
