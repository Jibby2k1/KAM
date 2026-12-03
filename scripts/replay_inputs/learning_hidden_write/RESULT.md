# E710 · Rank signs teach a direction before they teach a write

On all 64 constructed teacher worlds, crossing the task or nuisance
gadget gives the same training accuracy, objective trajectory and
parameter norm under the primary loss. Both get all 256 training
comparisons strict from the first update. At age 32, task crossing
reduces held task-score MSE by exactly \(1/4-2^{-66}\) relative to
nuisance crossing. At the limit the scores are \(5/64\) and \(21/64\).
The task crossing leaves the nuisance readout's MSE at \(21/64\).

Default supervision gets every training rank correct at initialization,
and every default hinge term is already flat over the entire stated
prior. Zero initialization therefore gives zero displacement and
task MSE \(21/64\). All arms also preserve the separate high-gap held
winner. The cardinal change is visible to the held group-indicator
write without producing a rank change in that probe.

| Training arm and loss | Limiting selected-coordinate magnitude | Task score MSE | Task write MSE at zero bias | Strict training |
| --- | --- | --- | --- | --- |
| Default, unit hinge | 0 | 21/64 | 0.01870422 | 256/256 |
| Nuisance crossing, unit hinge | 1/2 on nuisance | 21/64 | 0.01870422 | 256/256 |
| Task crossing, unit hinge | 1/2 on task | 5/64 | 0.00424807 | 256/256 |
| Task crossing, half hinge | 1/4 on task | 9/64 | 0.00761620 | 256/256 |
| Task crossing, logistic | 0.40105814 on task | 0.08791449 | 0.00469741 | 256/256 |

Rounded write values have rational enclosures in the exact receipt.
The two task hinge losses and logistic loss use exactly the same
observed comparison signs. Their different fitted offsets show that
successful ranks do not determine a cardinal write calibration.

## Exact dynamics and information floor

Let \(s\) be the sign revealed by a crossed gadget. The crossed pair
supplies two identical samples out of four, so its active squared
hinge derivative along the signed coordinate \(c=s\hat\theta_i\) is
\((c-m)/2\) at hinge margin \(m\). The other coordinate remains zero.
Ridge contributes \(c/2\). The step of size \(1/2\) therefore gives
\[
c_{t+1}=\tfrac12 c_t+\tfrac14 m,\qquad
c_t=\tfrac m2(1-2^{-t}).
\]
The entire path stays in the active hinge piece because its limit is
\(m/2<m\). The absolute norm is \(c_t\) for both active arms in every
world. Observations determine which coordinate enters the recurrence,
while the margin and ridge set its magnitude.

For logistic loss, the selected-coordinate map is
\(c\mapsto 3c/4+[4(1+e^c)]^{-1}\). Its derivative on \([0,1/2]\) is
positive and at most \(3/4\). It has a unique limit satisfying
\(c=(1+e^c)^{-1}\). Symmetric default rows have exactly cancelling
training gradients at zero under this loss.

A task sign leaves four equally weighted magnitudes indistinguishable.
The finite sign-only conditional means are \(\pm1/2\) and the exact
unavoidable within-sign MSE is \(5/64\). A nuisance sign has no
information about the task coordinate on the frozen Cartesian roster.
The task mean is then zero, with MSE floor \(21/64\). The unit-margin
hinge limit happens to attain the task conditional-mean floor. It still
has no casewise information about which of the four positive or negative
magnitudes generated a world. The alternative losses expose that
distinction without changing any observed labels.

## Verification and scope

The exact calculation checks key exposure and step by step rational
dynamics. The independent verifier differentiates all physical
comparisons with 80-digit Decimal arithmetic, matches conventional
ranks and objectives at every recorded age, and checks all 432
held probability-error enclosures. It re-derives the finite
information floor from buckets of identical observed signs. The
prospect, report, generated outputs and verifier are replayable
without external datasets or libraries.

The experiment fits two free score coordinates under a fixed loss and
frozen scale. It shows a directional effect of matched observation
design under a known optimizer. The held views use new readout
carriers of those same offsets. No learned feature map, unknown-world
generalization, or downstream model quality is measured.
