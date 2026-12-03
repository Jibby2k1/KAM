# Predictive Fisher movement and target correction

Fix a finite stock distribution \(p\), an observed target \(y\) with \(0<p_y<1\), and a realized terminal logit edit \(d\). Let \(r_i=d_i-\mathbb E_p d\) and \(g_i=\mathbf 1_{i=y}-p_y\). The stock predictive Fisher energy of the edit is \(\mathbb E_p r^2\). Its target correction is \(r_y\). The inner product \(\mathbb E_p(rg)=p_y r_y\) and the squared norm \(\mathbb E_p g^2=p_y(1-p_y)\) give an orthogonal decomposition:
\[
\mathbb E_p r^2
= \frac{p_y}{1-p_y}r_y^2+
\mathbb E_p\left[\left(r-\frac{r_y}{1-p_y}g\right)^2\right].
\]
The first term is the Fisher energy in the direction of the target indicator. The second term can grow while the correction stays zero. The lower bound on Fisher energy for a given correction is sharp and attained by an edit proportional to the centered target indicator. The exact likelihood identity substitutes \(r_y=\log[p_d(y)/p_y]+D_{\rm KL}(p\|p_d)\). The Fisher energy measures the squared size of the logit edit under the stock Fisher metric. The finite KL uses the full normalization of the edited distribution. [Exact likelihood identity](../README.md)

For three equally likely tokens, choose the first as target. The edits \((0,\log 2,-\log 2)\) and \((\log 2,0,-\log 2)\) have equal Fisher energy and equal forward KL. The first gives target probability \(2/7\) and log-loss gain \(\log(6/7)\). The second gives target probability \(4/7\) and gain \(\log(12/7)\). These edits illustrate why ranking physical directions by Fisher movement does not establish which direction improves target likelihood.

The Lean replay proves the decomposition, lower bound, sharpness witness and finite-gain substitution with warnings treated as errors and only standard axioms. Use Lean 4.23.0 and a built Mathlib v4.23.0 checkout. [Lean source](FisherTarget.lean) · [Replay script](check.sh) · [Axiom audit](lean-audit.txt)
