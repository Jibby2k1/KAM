# From a trained query to a rotation curve

A learned correction on two query coordinates has the form W |Vq + b| with componentwise absolute value. For the centered and reflected controls it may also have a constant offset or an overall sign. Solve Vq₀ + b = 0. On q = q₀ + r(cos θ, sin θ), subtract the value at q₀ and divide by r > 0. Up to a common sign the resulting field is

    F(θ) = u |cos(θ − α)| + v |cos(θ − β)|,

where each output column absorbs the corresponding projection length and α, β are the row angles of V. Shifting both angles rotates the plot without changing the energy at each frequency.

## The first two frequencies

The mean of absolute cosine is 2/π and its period is π. For m ≥ 1, its cosine coefficient at frequency 2m is

    (4/π) ∫₀^{π/2} cos θ cos(2mθ) dθ
    = (2/π) [sin((2m−1)π/2)/(2m−1) + sin((2m+1)π/2)/(2m+1)]
    = (4/π) (−1)^(m+1)/(4m²−1).

The first two amplitudes are 4/(3π) and −4/(15π). A phase shift mixes cosine and sine. Each has mean square ½, and their product averages to zero. With δ = α − β, the power in frequency 2m is

    8 [‖u‖² + ‖v‖² + 2(u·v) cos(2mδ)] / [π² (4m²−1)²].

At δ = π/2 the bracket is ‖u−v‖² at frequency two and ‖u+v‖² at frequency four. Sum these energies over the planes before forming ratios. For equal projection directions the perpendicular formula does not apply. The angle-dependent expression still describes a field on a circle when a shared center exists.

## Accounting for all frequencies

For a separation t reduced to [0,π], integrate the product of absolute cosines over a period. On [−π/2,π/2] the first cosine is nonnegative, while the shifted cosine changes sign at t−π/2. Subtract the integral below the split from the integral above it using the antiderivative θ cos(t)/2 + sin(2θ−t)/4. Divide by π and subtract the product of means to get the covariance

    K(t) = [sin t + (π/2 − t) cos t] / π − 4/π².

Extend K by evenness and periodicity. The covariance of F with its rotation by angle h is

    C(h) = (‖u‖² + ‖v‖²) K(h) + (u·v) [K(h+δ) + K(h−δ)].

We sum C over planes and divide by the summed C(0). This is a normalized angular autocorrelation. It does not compare different tokens. The same denominator is used for each frequency's share. A fixed constant added to F disappears under mean subtraction.

[Lean file](Harmonic.lean) · [Axiom audit](Harmonic.log). The five algebraic statements cover recentering one projection, invariance under negating the coordinates, the phase power identity in one output coordinate, the perpendicular coefficient scaling and the 25/26 threshold. The integrals and empirical evaluation above are outside those formal statements.
