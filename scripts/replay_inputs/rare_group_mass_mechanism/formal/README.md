# Separate group mass from conditional value changes

Hold the visible key bank and a binary partition \(G,C\) fixed. For a normalized attention row with group mass \(p\) and nonzero masses on both sides, the write is

\[
W(p,\mu)=p\mu_G+(1-p)\mu_C,
\]

where each \(\mu\) is a normalized conditional mean of that group's values. After an edit gives group mass \(q\) and conditional means \(\nu\), a mass pin keeps \(\nu_G,\nu_C\) and restores the stock group mass \(p\). The exact removed write is

\[
W(q,\nu)-W(p,\nu)=(q-p)(\nu_G-\nu_C).
\]

In any real normed value space its norm is \(|q-p|\,\lVert\nu_G-\nu_C\rVert\). The full edit splits as

\[
W(q,\nu)-W(p,\mu)
=p(\nu_G-\mu_G)+(1-p)(\nu_C-\mu_C)+(q-p)(\nu_G-\nu_C).
\]

Switching the order of the two changes exchanges the weights and the contrast in this formula. The interaction between the two orders is exactly \((q-p)[(\nu_G-\nu_C)-(\mu_G-\mu_C)]\).

For a softmax score displacement \(\Delta_i\), define the positive conditional partition factors
\[
Z_G=\frac{\sum_{i\in G}p_i e^{\Delta_i}}{p},
\qquad
Z_C=\frac{\sum_{i\in C}p_i e^{\Delta_i}}{1-p}.
\]
Then
\[
q=\frac{p Z_G}{p Z_G+(1-p)Z_C},\qquad
\operatorname{logit}q=\operatorname{logit}p+\log Z_G-\log Z_C .
\]
The exact mass shift is \(p(1-p)(Z_G-Z_C)/(pZ_G+(1-p)Z_C)\). The relative partition factor determines the direction of the change. A large conditional-mean contrast matters for the pinned write when the edit also moves group mass.

Lean verifies the identities for finite normalized weights, positive masses for log odds, and the norm equality and bound. The rational replay tests 1,134 partition-and-tilt pairs on a four-slot bank. These identities apply at the specified value read and can also be used after a fixed linear output projection. Downstream decoder sensitivity and the empirical frequency of large shifts are separate measurements.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11
```
