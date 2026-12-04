# Can a control move the same distance while keeping evidence mass fixed?

The registered HotpotQA comparison moves probability to an annotated subset of the four selected tokens. When two are annotated, the only disjoint two-token subset is the complement. Giving that complement the same signed mass change reverses the evidence edit. A different control asks how much of the response is due to the size of the write alone. This is a prospective feasibility calculation. A native answer comparison requires separate registration and fresh held data. [Primary subset-controlled comparison](STABLE_SUPPORT_CAUSAL_PLAN.md)

For a positive reference row \(q\), let \(A\) be the linear map from changes of the four weights to the value write in real arithmetic, including any fixed linear output projection. A displacement \(h\) preserves both group totals when \(\sum_i h_i=0\) and \(\sum_{i\in E}h_i=0\). With four positions and a proper nonempty evidence group, these two independent constraints leave two weight directions. Choose a reference position inside each group. Moving weight between the reference and any other position in its group gives an explicit basis for the two directions. Both transfers keep all unselected positions at zero.

Write the two directions as \(u,v\). For a target evidence write \(d\), put \(a=\langle d,Au\rangle\) and \(b=\langle d,Av\rangle\). The direction \(h=bu-av\) gives \(\langle d,Ah\rangle=ba-ab=0\). When \(a=b=0\), take \(h=u\). If \(Au,Av\) are linearly independent, this construction gives a nonzero written displacement. Scaling by \(\lVert d\rVert/\lVert Ah\rVert\) produces the same ideal write norm and leaves the gold and background masses exactly as they were.

Positive weights restrict admissible scale. For the chosen direction \(h\), a positive step preserves strict positivity only below \(\min_{h_i<0}q_i/(-h_i)\). The negative direction has bound \(\min_{h_i>0}q_i/h_i\). Check both signs and publish the feasible fraction before opening outcomes. This is an exact ray bound. When both transfer images are already orthogonal to the target, choosing one ray leaves other available rays untested.

The norm comparison concerns the displacement. The norm of the resulting residual also depends on its inner product with the original residual. A control can match one while missing the other. Check both on issued BF16 residuals and measure the realized angle and actual group-mass drift. Rounding can destroy orthogonality or map an intended nonzero change to a no-op. A failure of these physical checks leaves the ideal construction as a feasibility result. [Example of dose rounding in a native task](../oracle_value_path/wikisql_fixed_route_donor/NATIVE_FIDELITY.md)

Lean checks the orthogonal construction, norm scaling and a sufficient positivity radius for both signs. The FP64 fixture tests 192 generated projected banks and explicit cases where the selected ray or value rank fails. [Checked derivation](../../../docs/research/WithinGroupMatchedWrite.lean) · [Generated fixture](fixture_mass_neutral_control.py)

## When the two norms cannot both match

Suppose the allowed written controls lie on a line with unit direction \(u\). Write \(b\) for the original residual, \(d\) for the real edit and \(s=\|d\|\) for its size. Matching the displacement restricts the control to \(+su\) and \(-su\). In the squared result-norm comparison the original residual norm and matched displacement norm cancel, leaving only the inner product with \(b\). The best absolute mismatch is exactly

\[
2\big|s\,|\langle b,u\rangle|-|\langle b,d\rangle|\big|.
\]

The two norms match when this expression is zero and the required sign preserves positive probabilities. A positivity constraint can only raise the minimum. For relative result-norm tolerance \(\epsilon\) and an exact displacement match, the squared mismatch must be at most \(\epsilon(2+\epsilon)\|b+d\|^2\). A lower bound above that threshold excludes both signs before rounding. For example, take \(b=d=(1,0)\) and allow vertical controls. Both control displacements have length one, just like \(d\). Their result vectors have squared norm 2, while the real edit lands at squared norm 4. [Sharp Lean bound, relative tolerance, and exact example](../../../docs/research/MatchedWriteLine.lean)

![Two circles show the positions that match each norm. The allowed vertical controls intersect the displacement circle at two points inside the result-norm circle.](../../../docs/demo/media/matched-write-line.png)

[Vector figure](../../../docs/demo/media/matched-write-line.pdf) · [Figure reproduction](plot_matched_write_line.py)
