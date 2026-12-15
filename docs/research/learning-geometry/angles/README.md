# Can a learned bend do something separate splines cannot?

**Yes, locally.** Let each coordinate have any curve it wants. Add the two results. On the four corners (±1, ±1), improving both diagonal corners while keeping both off-diagonal corners low is impossible. Increasing a single-coordinate contribution changes a whole row or a whole column. A bend across coordinates can do it immediately.

![The two bends, and the interaction measured in trained heads](angles.png)

For example, |x+y|/2 has diagonal values 1 and off-diagonal values 0. Even the best additive predictor has root mean squared error 0.5. The constant 0.5 reaches this limit. More knots on the same separate axes cannot help.

## The exact error

Write R for the alternating sum of the four corner values in order ++, +−, −+, −−. For a scalar output w(|ax+by|−c), let u = R/4 = w(|a+b|−|a−b|)/2. Every additive candidate has alternating sum zero. Its mean squared error splits into u² plus its mean squared error against the target with the checkerboard component u·xy removed. The latter target is constant for this bend. [Four Lean theorems](Contrast.lean) prove cancellation, the coefficient, the error identity and attainability. [Axiom audit](Contrast.log).

For two bends with linear readout W, add the two signed contributions before squaring. A residual connection and centering terms are additive. They cancel. We verified the vector formula against a least-squares fit of the three additive corner features 1, x, y in [contrast.py](contrast.py).

## Can a better choice of axes erase the effect?

A single bend can be aligned with one axis. For two bends an orthogonal rotation may leave a mismatch. Here is the additional argument, by hand. Normalize both input directions to unit length and absorb their lengths into the respective columns of W to get B. In any orthonormal frame the squared checkerboard coefficient of each normalized bend is the smaller squared coordinate, since (|a+b|−|a−b|)²/4 = min(a²,b²).

For each direction choose its nearer axis. If both choose the same axis, the largest possible sum of their squared projections onto it is 1 + |dot| by the two eigenvalues of the sum of their outer products. If they choose different axes, rotate the second direction by 90 degrees to reduce to the first case, replacing |dot| by |det|. Maximizing over the two choices leaves a minimum sum of missed squares of 1 − max(|dot|, |det|). Therefore the squared vector error in **every** frame is at least this number times the smallest singular value of B squared. [Two additional Lean theorems](Frame.lean) verify the scalar lower bound for every frame using a direct algebraic proof ([axiom audit](Frame.log)). The singular value and attainability arguments here are by hand. For an upper bound evaluate the polar orthogonal frame of the two unit rows directly. [Numerical check](axes.py). The bounds describe choosing separate axes for each pair and testing the corners in those axes. They do not optimize a fixed data distribution.

## What the small decoders learned

We used [the offset study](../offsets/README.md), specifically the 512-update fits trained from the beginning with offsets held at zero. For each of 16 starts × four variants × two layers, we measured 48 pairs of coordinates. We average squared error across both outputs and all pairs before taking the root, then average those roots over starts and layers. All 6,144 pairs gave positive numerical lower bounds in float64. This is a numerical observation about the stored coefficients, without a certified roundoff guarantee.

| Starting directions | Mean absolute cosine | Initial axes RMS × 1000 | Best orthogonal frame bounds × 1000 |
|---|---:|---:|---:|
| Random perpendicular | .0515 | 5.83 | 0.98–5.73 |
| Random perpendicular, centered | .0433 | 6.32 | 1.43–4.89 |
| Diagonal | .0468 | 5.35 | 0.89–5.19 |
| Diagonal, centered | .0390 | 5.84 | 1.32–4.32 |

Freezing the original directions or restoring them while retaining trained lengths and output weights gave zero interaction in the starting frame to numerical precision. Restoring only the original lengths left RMS × 1000 of 5.55, 6.11, 5.09 and 5.65. [Measurements](contrast.csv) · [Bounds](axes.csv) · [Plot script](plot.py).

**Limits.** An unrestricted invertible linear change of coordinates can align any two independent input directions. The argument concerns fixed orthonormal axes and a single local additive readout. A deeper spline network can mix coordinates. Earlier learned projections can change the frame. Corners are synthetic probes, and a nonzero interaction need never improve a token prediction. No general architecture ranking follows.

The CSVs and plot script reproduce the figure without a checkpoint. The two measurement scripts document extraction and require the original private training receipts.
