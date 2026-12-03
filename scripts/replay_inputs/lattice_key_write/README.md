# Exact write thresholds for lattice keys

## Replace exponential queries with positive variables

On a finite bank, write \(U(q)=\sum_i p_i(q)v_i\) with \(p_i(q)\propto w_i e^{q^\mathsf T k_i}\) and \(w_i>0\). Suppose each key coordinate lies on a common rational lattice. Shift all keys by the same vector so the lattice exponents \(n_{ij}\) are nonnegative integers. The shift adds the same score to each slot. With coordinate spacing \(h_j>0\), put \(x_j=e^{h_j q_j}\). These variables range over the whole positive orthant. The unnormalized weights become
\[
 a_i(x)=w_i\prod_j x_j^{n_{ij}}.
\]
For scalar or vector values, each write coordinate is a polynomial numerator divided by the same positive polynomial \(Q(x)=\sum_i a_i(x)\). A scalar write threshold \(u\) is therefore the polynomial inequality \(\sum_i a_i(x)(v_i-u)\ge0\). Vector tolerances give pairs of inequalities in each output coordinate.

Around a fixed query anchor, absorb its positive factors into \(w_i\) and write the edit in the same variables. A score-oscillation limit \(\log R\) is equivalent to \(x^{n_i}\le R\,x^{n_j}\) for every pair of keys. These are polynomial inequalities. With rational effective weights, values, target and \(R\), real quantifier elimination can decide existence. Dyadic keys with wide denominators can give extremely large degrees. The reduction identifies the exact question and small exact witnesses. It provides no runtime guarantee for a trained bank. The Lean file checks the one-dimensional score, threshold and budget transformations used below.

## A sharp three-key difference

Use keys \(0,1,2\), weights \(1,1,2\), and scalar values \(0,1,0\). With \(t=e^q\), the write is
\[
U(t)=\frac{t}{1+t+2t^2}.
\]
The unrestricted maximum is \(1/(1+2\sqrt 2)\) at \(t=1/\sqrt2\). Multiplying by its positive denominator reduces the bound to \((\sqrt2\,t-1)^2\ge0\).

An oscillation budget of \(\log(16/9)\) around \(q=0\) requires \(t^2\in[9/16,16/9]\). In particular \(t\ge3/4\). The sharp budgeted maximum is \(6/23\) at \(t=3/4\). Multiplying the desired inequality by positive denominators leaves \((4t-3)(3t-2)\ge0\). The target \(261/1000\) lies strictly above \(6/23\). The query with \(e^q=(739+\sqrt{1153})/1044\) writes that target exactly outside the budget. This example separates a finite score constraint from an obstruction at every query norm. [Budgeted trained-head measurement](../fixed_key_logit_budget/RESULT.md)

## Limits of the family

The finite exponential-family closure gives a complementary description. Let \(p(q_n)\) converge and let \(S\) be its positive support. Choose \(i_0\in S\). Finite limits of log probability ratios on \(S\) give finite limits of the dot differences \(q_n^\mathsf T(k_i-k_{i_0})\). The component of \(q_n\) in the span of those differences converges because the induced linear map is one-to-one on that span. Subtract that bounded component. The remaining query differences are zero on \(S\) and eventually strictly negative for every key outside \(S\). A single late query thus exposes exactly this support. Conversely a finite query restricted to an exposed face appears as a limit by adding a large multiple of one exposing vector. The write closure is the continuous value image of these face-restricted distributions. This is the finite instance of classical exponential-family closure results. [Csiszár and Matúš](https://arxiv.org/abs/math/0503653) · [Rauh, Kahle and Ay](https://www.sciencedirect.com/science/article/pii/S0888613X11000375)

The closure derivation concerns limits. The polynomial test uses strictly positive variables and therefore checks exactly finite queries under its lattice assumptions. Scalar payoff bounds can be simpler than deciding joint membership. [Exposed-key payoff bound](../exposed_key_write_limit/README.md)
