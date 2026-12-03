# Controlling a finite softmax edit

Let \(p\) be a positive row and \(d\) a centered logit edit with \(\mathbb E_p d=0\) and \(\mathbb E_p d^2=\sigma^2\). The normalized edit is \(q_i=p_i e^{d_i}/Z\), where \(Z=\mathbb E_p e^d\). The exact forward KL is \(D_{\rm KL}(p\|q)=\log Z\).

The two-slot rare-key construction has \(\sigma\to0\) while \(q\) leaves nearly all of the stock support mass behind. This is nonuniformity across stock rows. A maximum positive logit edit restores a uniform bound. For \(d_i\le M\) with \(M>0\), the integral remainder gives
\[
 e^{d_i}-1-d_i
 =d_i^2\int_0^1 (1-t)e^{td_i}\,dt
 \le d_i^2\frac{e^M-1-M}{M^2}.
\]
Write \(c(M)=(e^M-1-M)/M^2\). Summing under the stock row yields
\[
 D_{\rm KL}(p\|q)\le\log(1+c(M)\sigma^2),\qquad
 \operatorname{TV}(p,q)\le\sqrt{\tfrac12\log(1+c(M)\sigma^2)}.
\]
The second inequality is Pinsker's inequality. The corresponding write displacement is at most the total variation times the diameter of the value bank. These bounds apply to one row and its finite edit. For signed tests apply them to both \(d\) and \(-d\). This is the classical Bennett moment bound applied to the softmax normalizer. [Bennett](https://doi.org/10.1080/01621459.1962.10482149) · [Checked counterexample](README.md) · [Checked value transmission](../finite_moment_write_bound/README.md)

For a stock-fixed group \(G\), its edited log odds equal its stock log odds plus the difference between the conditional log normalizers of \(G\) and its complement. Replacing only the group mass leaves the within-group conditional rows intact. The native experiments can therefore test finite tail amplification directly at the head before measuring the suffix. [Matched group-mass protocol](../rare_group_mass_mechanism/PROSPECTIVE_E769.md)
