# Can a single preference shift repair all four decisions?

Let z₀, z₁, z₂ and z₃ be the decoder’s V-minus-W logit gaps on the original, value swap, cue swap and double swap. The desired signs are +, −, −, +. A tie fails. We ask how well an oracle could do if it saw all four gaps and could add a single real number b to each of them.

Define P = min(z₀,z₃), the weakest view that should favor V, and N = max(z₁,z₂), the strongest preference for V among views that should favor W. The shift must satisfy **−P < b < −N**. A successful shift exists precisely when **P > N**. Equality puts both groups on the same boundary and rules out a strict win.

## How much separation is available?

The worst signed margin is the smaller of P + b and −N − b. One rises at unit slope, the other falls at unit slope. Their intersection gives the unique best bias, even if success is impossible.

- Best bias b⋆ = −(P + N)/2.
- Best margin h = (P − N)/2.
- Margin at any bias b is h − |b − b⋆|.

For a positive h, the tolerated bias error is strictly less than h. At a fixed logit scale a required margin above τ is attainable exactly when h > τ. A positive common rescaling preserves strict feasibility but changes margin units. Even applying the same strictly increasing function to all four gaps preserves feasibility, because their ordering is unchanged.

## Where the interaction goes

Define the value, cue and interaction coefficients on each quartet.

| Coefficient | Signed average |
|---|---|
| v | (z₀ − z₁ + z₂ − z₃) / 4 |
| c | (z₀ + z₁ − z₂ − z₃) / 4 |
| D | (z₀ − z₁ − z₂ + z₃) / 4 |

Each view that should favor V must outrank both views that should favor W. The four half-differences between these groups are D + v, D − v, D + c and D − c. Taking their minimum gives **h = D − max(|v|, |c|)**. A positive interaction can still leave one cross-group ordering wrong. Apply this test separately to each quartet before averaging across rows.

Three examples have identical mean 4, interaction D = 1 and uncorrected preference for V on every view.

| Logit gaps | P | N | Best margin | Four strict wins possible? |
|---|---:|---:|---:|---|
| 5, 3, 3, 5 | 5 | 3 | +1 | Yes |
| 6, 2, 4, 4 | 4 | 4 | 0 | No, tie |
| 7, 1, 5, 3 | 3 | 5 | −1 | No, reversed ordering |

Subtracting the quartet mean can also miss a repair. The gaps (2.5, −1, −1, −0.5) already average to zero. Shifting by 0.75 makes all four signs correct with worst margin 0.25.

## What this measures

The fraction of rows with h > 0 is an exact upper bound for any correction restricted to one common offset per quartet. The oracle can attain it by choosing b⋆ independently on each row. A real decoder sees one input, and a shared calibration rule may lack the other views or the right bias. A failure under this restriction leaves open any intervention that changes the ordering across edits. A positive h by itself gives no evidence of learning or natural next-token accuracy.

[PreferenceCeiling.lean](PreferenceCeiling.lean) proves the margin curve, equivalences, invariance and examples over real scores. Its [axiom audit](PreferenceCeiling.audit) covers the mathematical statements. Numerical tolerances and measured rates remain empirical checks.

To check the proof with Lean and Mathlib v4.23.0, run `lake env lean -DwarningAsError=true PreferenceCeiling.lean` from a project with that dependency. Each theorem prints its axiom dependencies.
