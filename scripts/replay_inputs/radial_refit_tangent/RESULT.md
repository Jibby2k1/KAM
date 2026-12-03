# First-order effect of a score feature after query refitting

Fix one positive base probability row \(p\), a visible bank, and its prepared keys and value vectors. Add \(th\) to the logits. For example, \(h\) may be the radial key-energy term. A fixed-key dot refit chooses each query independently to match the resulting key means at the same dose. Let \(w\) be the component of centered \(h\) orthogonal to the centered key-score span, under the inner product \(\langle f,g\rangle_p=\sum_i p_i f_i g_i\).

The difference of the two probability rows has derivative \(p_iw_i\) in coordinate \(i\) at zero dose. A scalar value read has derivative \(\mathbb E_p[vw]\). Thus the part of the new score that dot cannot absorb can still disappear when the head writes its value. Matching the key means preserves affine functions of the keys at every dose. A value that is only orthogonal to the current \(w\) can first respond at second order. The KL divergence between the tilted row and its moment refit has quadratic coefficient \(\mathbb E_p[w^2]/2\). [Prespecified derivation and scope](PROSPECTIVE_E694.md) · [27 checked statements](formal/README.md)

The Lean package proves the projection and differential identities, including the actual derivative of a normalized exponential tilt and uniqueness of the projecting tangent for a differentiable refit. A separate analytic argument supplies local refit existence through the implicit function theorem and the KL Taylor remainder. The finite weighted geometry is insensitive to an invertible shear or duplication of the key coordinates.

## Generated checks

Rational projection checks pass on all 256 frozen synthetic banks. The score residual is nonzero in all 256. An independent high-precision refit at both signs of the dose reproduces the local prediction on the first 16 banks as the step shrinks. The worst moment residual over these fits is below \(2.37\times 10^{-49}\). The table reports the maximum absolute deviation from the analytic coefficient on those banks. [Numerical receipt](generated.safe.json)

| Absolute dose | Probability derivative | Value derivative | KL second derivative |
| --- | ---: | ---: | ---: |
| 0.0100 | 0.071394 | 0.651702 | 7.976524 |
| 0.0050 | 0.018030 | 0.166322 | 2.024732 |
| 0.0025 | 0.004519 | 0.041793 | 0.508130 |

A four-key fixture has exactly zero first-order read change and exact read second derivative \(3/4\). At dose \(10^{-4}\) its observed positive difference is \(3.749999989219\times10^{-9}\). This distinguishes a local null from equal reads at every dose and uses a fixed artificial payload.

Run the independent standard-library fixture using Python 3.11.

    python3.11 -B fixture_e694.py | cmp - generated.safe.json

A trained head introduces observed key/value alignment and a subsequent model suffix. Validate both separately before treating a forward-KL gap as evidence of a functional retrieval benefit.
