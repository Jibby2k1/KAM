# Matched projected-gradient controls for a frozen reader

Fix one recipient, source bank, checkpoint fit and dose. Let \(g_R,g_S\) be the gold-conditioned Frobenius gradients of the frozen smooth reader at its two stock hosts. The registered bank rows have matching coordinates across the hosts. Write \(g=\bar g=(g_R+g_S)/2\) for their mean and \(p=P_Sg\), where the same subspace \(S\) permits arbitrary rows in the nominal up-weight output span at both hosts. Fix a common odd-displacement norm \(r>0\). If there are \(n\) registered rows and the nominal RMS is \(d\), then \(r=d\sqrt n\). The inherited [reader-capacity theorem](https://github.com/Jibby2k1/KAM/blob/main/scripts/replay_inputs/frozen_suffix_reader_metric/formal/ReaderValueCapacity.lean) established the individual ball optimum. These results pair equality cases at the same positive radius.

## Use one common ray per bank

For any common signed ray \(v\), the average host slope is \(\tfrac12(\langle g_R,v\rangle+\langle g_S,v\rangle)=\langle\bar g,v\rangle\). Projection is linear for the fixed subspace, so \(P_S\bar g=(P_Sg_R+P_Sg_S)/2\). Choosing a single full or projected direction from the corresponding mean optimizes the shared ray over both hosts. The larger, host-specific oracle can use two different directions. Its unconstrained average \(r(\|g_R\|+\|g_S\|)/2\) bounds the common full optimum \(r\|\bar g\|\), by the triangle inequality. The same comparison holds for the projected covectors. Opposite host gradients can make the common capacity zero even when both separate capacities are high.

## Direction, capacity and alignment

If \(g\ne0\) and \(p\ne0\), the exact ascent controls are \(v_F=r g/\|g\|\) in the full space and \(v_S=r p/\|p\|\) in \(S\). They have equal norm \(r\) and attain signed slopes \(r\|g\|\) and \(r\|p\|\), respectively. Their opposites attain the corresponding negative slopes. Write \(\rho=\|p\|/\|g\|\). The ratio of their positive optimal gains is \(\rho\). It is also their mutual cosine since \(\langle g,p\rangle=\|p\|^2\), and their squared distance is \(2r^2(1-\rho)\). A low retained gradient norm and a large angle between the two oracle controls express the same local geometry.

For any in-span donor direction \(u\) rescaled to norm \(r\), set \(\eta=\cos(p,u)\). Its normalized signed gain against the full optimum is \(\rho\eta\), and its deficit splits exactly into two nonnegative components.

\[
1-\frac{\langle g,u\rangle}{r\|g\|}
= \underbrace{(1-\rho)}_{\text{capacity loss}}
+ \underbrace{\rho(1-\eta)}_{\text{alignment loss}}.
\]

The unnormalized counterparts are \(r(\|g\|-\|p\|)\) and \(r\|p\|-\langle g,u\rangle\). The central contrast remains signed. A donor pointing away from \(p\) has negative gain, so the second component can exceed \(\rho\). Report per-cell values and preserve the matched comparison when pooling. The average of per-cell ratios generally differs from the ratio of pooled slopes.

If \(g=0\), every first-order gain is zero and the full optimal direction is undefined. If \(g\ne0\) and \(p=0\), the capacity fraction is zero and every in-span first-order gain is zero. A positive-radius in-span vector exists exactly when \(S\) is nontrivial. The projected ascent direction is still undefined, and no arbitrary direction is an equivalent finite-dose control. A zero or unresolved projection calls for a prespecified technical outcome and an explicit denominator. The Lean theorems distinguish the exact zero case from an operational numerical cutoff.

## Represented and finite-radius contrasts

In each bank, choose the full and projected rays to increase the mean of the same fixed scalar score at the two hosts. Use a single signed ray at both hosts and maximize in the same sense separately in W and C. Taking a negative editorial gradient to optimize witness-minus-editorial retrospectively would change the intervention. Report both banks and hosts individually. A difference between full and projected gains is a comparison of available directions at one frozen cut, not evidence-specific selection or a deployable policy. The gold-conditioned physical oracle is distinct from the archived donor ray originally oriented by the two evidence worlds.

Given represented positive and negative endpoint words, use the actual odd displacement in each bank, host and oracle arm. Even with one nominal ray, the two hosts' represented displacements can differ. Write \(\bar o=(o_R+o_S)/2\), \(\Delta_o=(o_R-o_S)/2\) and \(\Delta_g=(g_R-g_S)/2\). Then

\[
\tfrac12(\langle g_R,o_R\rangle+\langle g_S,o_S\rangle)
=\langle\bar g,\bar o\rangle+\langle\Delta_g,\Delta_o\rangle.
\]

The second term is required in the exact physical slope if host issuance differs. For the single-host or exactly common-ray formula, denote the full and projected odd displacements by \(o_F,o_S\). BF16 endpoint rounding may leave the nominal subspace or introduce a midpoint displacement. Record \(e_i=\|o_i-v_i\|\) for each arm. If an ideal ray is \(v_i=r d_i\) with \(\|d_i\|=1\), then

\[
e_i^2=(\|o_i\|-r)^2+2r\|o_i\|\big(1-\cos(o_i,d_i)\big)
\]

for nonzero \(o_i\). This accounts for both achieved norm and angle. For an actual issued donor outside \(S\), the exact in-span alignment formula applies to its separate projected component at that component's norm. Report the signed off-span gradient contribution separately.

If \(O_F,O_S\) are the finite signed odd responses and an independently valid per-arm allowance \(B_i\) bounds \(|O_i-\langle g,o_i\rangle|\), then

\[
\left|(O_F-O_S)-r(\|g\|-\|p\|)\right|
\le B_F+B_S+\|g\|(e_F+e_S).
\]

The first two terms can include the finite-shadow remainder, derivative numerical error, and native-minus-shadow discrepancy. The checked smooth midpoint bounds apply only under their own differentiability assumptions and certified constants. They do not differentiate BF16 or establish a native error bound from the current score report. For two hosts with one ideal ray per arm, average the corresponding per-host error allowances. Each host's two ray errors are weighted by its own gradient norm, while the target ideal difference uses the norm of the mean gradient and its projection. Report the actual VJP at each issued displacement in addition to any certified interval. Geometric insufficiency requires interpreting the full and projected controls at a common dose with actual issuance and finite error accounted for. Strong projected gain and a much weaker donor support an alignment limitation in the same ideal span. A weak projected gain despite a strong full gain points to limited local span capacity. Weak or technically unmatched full response leaves this diagnostic inconclusive at the tested dose.

## Replay

Use Lean 4.23.0, the built Mathlib v4.23.0 checkout at 37df177aaa770670452312393d4e84aaad56e7b6, and the existing KAM `frozen_suffix_reader_metric/formal/ReaderValueCapacity.lean` file. The replay checks that parent's source SHA-256 and compiles it with this scratch module. The exact [audit](lean-axioms.txt) contains twelve theorem checks with warnings treated as errors. Only `propext`, `Classical.choice`, and `Quot.sound` occur.

~~~sh
sh check.sh /path/to/mathlib /path/to/lean /path/to/ReaderValueCapacity.lean
~~~
