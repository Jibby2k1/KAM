# Square completion for the regular signed rank-one ridge objective

For each observed edge let \(y\in\{-1,1\}\) be its label and let \(u,v\) be the endpoint factors. For a coefficient \(\rho\) the following identity is exact.

\[
(uv-y)^2+\rho(u^2+v^2)
=(uv-(1-\rho)y)^2+\rho(u-yv)^2+2\rho-\rho^2.
\]

If the observed graph is \(d\)-regular with \(m\) edges, each factor square occurs \(d\) times on the left. Set \(\rho=m\lambda/d\), where \(\lambda\) is the coefficient of the ridge. The objective formed by the mean of half the squared edge error plus half the ridge is at least \(\rho-\rho^2/2\) for \(\rho\ge0\). A coherent signed teacher factors the observed labels as \(y_{ij}=a_i b_j\). If \(\rho\le1\), multiplying both true sign factors by \(\sqrt{1-\rho}\) makes both squared residual terms vanish. Each wrong or tied observed edge contributes at least \((1-\rho)^2/(2m)\) above this optimum. The certificate is about the objective and its attainable ridge-scaled optimum, independently of the chosen optimizer.

In the generated connectivity study, \(m=32\), \(d=2\) and \(\lambda=1/2048\). Thus \(\rho=1/128\) and the exact optimum is \(255/32768\). The Lean audit uses the regular incidence equation as a premise. The independent rational fixture checks incidence and the identity on a degree-two graph, including signed attainments and a wrong-edge bound. [Generated connectivity study](../paired_connectivity/RESULT_E524.md) · [Local-minimum audit](../paired_connectivity_curvature/README.md)

Check with `./check.sh /path/to/mathlib /path/to/lean /path/to/python3`. Use Lean 4.23.0 and built Mathlib at `37df177aaa770670452312393d4e84aaad56e7b6`.
