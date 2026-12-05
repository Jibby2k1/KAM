# Can a query learn an odd three-factor interaction?

Earlier generated work isolated even query curvature on products of two factors. Here the correct candidate follows the sign of the product of three factors. Every family includes all eight sign patterns and both signs of the same orthogonal nuisance vector. The full query and answer therefore both reverse under reflection in the colocated condition. A bias-free one-layer SiLU head with fixed opposite keys has an exactly linear odd part. It cannot strictly solve all 16 views. The named restriction concerns this scoring head and input representation. Moving the third factor to the key gives the query an even two-factor problem while preserving the target. [Earlier two-factor study](../query_curvature_learning_dynamics/PROTOCOL.md)

Use twelve query coordinates in a fixed independent orthogonal basis per fit. Three are allocated to factors and nine to nuisance. There are two opposite candidate scores. Compare the following heads with the same 12 inward rows, starting tensors and zero outward readout. Every fit evaluates the same four feature terms with a fixed coefficient mask. No head receives the latent factors directly.

| Head | Activation |
| --- | --- |
| Affine | x |
| Ordinary SiLU | x + E(x), where E(x) = x tanh(x/2) |
| Shifted odd correction | x + E(x) + G(x) |
| Cubic control | x + E(x) + x³/6 |

Here G(x) = E′(1)x − [E(x+1) − E(x−1)]/2. It is odd, has zero derivative at zero, and leaves the ordinary SiLU even component unchanged. No per-fit tuning selects the shift or gain. The cubic control supplies an independent explicit odd polynomial feature at the same location. Compare with the exact latent product oracle, which is an unfitted data control. In the split lane the query receives the first two factors and the third is signed into the two candidate scalars. Both lanes have the same input width and nuisance dimensions, parameter count, data schedule and phase lengths.

Fit eight paired seeds. Use magnitudes 0.50, 0.72, 1.00, 1.35, 1.62 and 1.90. Assign the full magnitude triple to fit, development or held by the sum of its three indices modulo three. Every pair of magnitudes occurs in every role. Each source role has independent nuisance draws, normal scale 0.24, and three groups per triple. A separate held stress panel keeps the held magnitude cells with independent nuisance at 0.48. Save ages 0, 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512. Each fit runs 512 AdamW updates using 12 whole groups per update, learning rate 0.006 and weight decay 0.01. Seal weights and development curves before constructing either held panel.

The primary contrast is the eight paired fits’ shifted-odd minus ordinary SiLU difference in strict 16-view held accuracy averaged by trapezoid over log₂ updates 1–512. Also report the same contrast in mean held logistic loss, per-fit endpoints and stress performance. Use 20,000 paired fit-seed bootstrap draws with a two-sided percentile interval. A strictly positive lower endpoint supports improved acquisition in this generated comparison. The split result is a placement control. For the two modified heads, test removing the odd addition and isolating that addition at each age on the same weights and held families. Report their accuracy and the target-aligned odd interaction averaged over nuisance signs. Taking the antipodal odd part of the ordinary head must still fail the full mirrored family. Use a strict margin tolerance of 10⁻⁹.

The experiment measures a finite generated capability and acquisition trajectory. It supplies no claim about the frequency of odd three-factor interactions in language or about long-run convergence.
