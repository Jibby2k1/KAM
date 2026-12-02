# Exact optimum of the frozen numerical objective

Use the registered objective with \(n\) query axes, \(n\) key axes and \(m=2n\). For each observed edge let \(z_{ij}=y_{ij}u_i v_j\). Since every axis has degree two, the bound \(2|u_i v_j|\le u_i^2+v_j^2\) gives
\[
\sum_{(i,j)\in E}|z_{ij}|\le \|u\|^2+\|v\|^2.
\]
Consequently the registered penalty is at least \(\lambda/m\) times the sum of \(|z_{ij}|\), where \(\lambda=2^{-7}\), and
\[
L(u,v)\ge \frac1m\sum_{(i,j)\in E}
 \left(\frac12(z_{ij}-1)^2+\lambda|z_{ij}|\right).
\]
For each real \(z\) and \(0<\lambda<1\), the scalar minimum occurs at \(z=1-\lambda\), with value \(\lambda-\lambda^2/2\). For \(z\ge0\) this follows by completing the square. For \(z<0\) the distance from 1 exceeds 1 and the nonnegative penalty increases the term.

Set \(u_i=\sqrt{1-\lambda}\,a_i\) and \(v_j=\sqrt{1-\lambda}\,b_j\). Every signed product then equals \(1-\lambda\) and the inequality on the factor penalty is equality. Both observed graphs, in every registered gauge world, therefore admit the exact common optimum \(255/32768=0.007781982421875\) and classify all their observed training signs strictly. The optimization gap of the finite Adam result can be measured against a known optimum independently of the identifiability of unseen products.

This algebraic audit was added after the frozen fits. It changed no update, seed, metric, decision or fit artifact. The proof is an exact objective calculation with independent rational checks. Which stationary points another optimizer would find remains open.
