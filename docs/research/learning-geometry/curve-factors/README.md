# What moved between updates 128 and 512?

On circular probes, the largest contribution came from changing the strength of the bends. Changes in the directions receiving their output came next. The direction and location of each bend itself moved comparatively little by this measure.

![Three-factor decomposition on the unit circle](factors.png)

The left panel measures the full change after removing the best affine part of each plane's response. On the right we first rescale the later function so its total squared response across the block matches the earlier one. Even then, some bends can grow stronger relative to others. The orange share ranges from 1.5% to 4.9% on the right.

## Why the original comparison needed a correction

For one learned bend write the output as w |v · x + b|. Multiply v and b by a positive constant and divide w by that constant. Every prediction stays the same. [Try moving the scale](https://www.raulv.dev/KAM/results.html#curve-factors).

Initially we normalized the incoming vector v and let the outgoing weight absorb its length. The outgoing side then received **96.6–99.1%** of the projected change across the eight original-size block means. Even after matching overall size it received 95.1–98.5%. All 16 tests of whether its mean exceeded half passed in that convention. Yet normalizing the outgoing weight instead gave it only **27.3–30.5%** at original size. The same two endpoint functions permit both answers.

## A three-part alternative

For nonzero input and output vectors, write each bend as a product of three factors.

- **Amplitude** is the product of the lengths of w and v.
- **Output direction** is the unit vector pointing along w.
- **Feature** is the absolute value of the projection along the unit direction of v plus the signed offset b divided by the length of v, with the offset inside the absolute value.

This assignment survives positive rescaling of the two weight vectors. Flipping both the incoming vector and its bias leaves the feature unchanged. We track each bend by its optimizer index. Matching by the closest unoriented incoming directions agreed in all 6,144 plane trajectories.

Replace the three factors one at a time. Average the effect of each replacement over all six orders. For a scalar product changing from a x u to b y v, the contribution from a changing to b is

    (b − a) (2 x u + y u + x v + 2 y v) / 6.

The endpoint products get twice the weight because that factor can come first in two orders or last in two orders. The three contributions sum to the function change. We project each contribution onto the total change and divide by the squared length of that change, pooling over angles, outputs and all 48 planes within a block. These signed shares sum to one and need not be probabilities. We then average over 16 starts.

On the unit circle at original size, amplitude accounted for 67.3–71.6%, output direction 27.3–30.5%, and feature movement 0.9–3.4% across the eight means. With 1,024 shared Gaussian points scaled to expected squared radius one, the corresponding ranges were 69.3–78.1%, 21.3–30.1% and 0.4–0.8%. The three-factor and alternative normalization analyses are exploratory.

## Limits and verification

The probes use fixed coordinates, not queries sampled from the decoder. Each plane is evaluated at 256 angles around zero. We remove its intercept and both linear modes by projection. The primary two-part comparison also uses radii 0.5 and 2 as sensitivity checks. Doubling the unit-circle grid changed the individual output shares by less than 0.00015. Direct least squares and mixed endpoint products reproduced the main estimates. No performance conclusion follows from the sizes of these movements. In particular, a small change can be highly relevant to the task.

The verified [training trajectories](../curve-time/) cover two initializations, original and centered training, and both blocks. The registered tests use 100,000 paired draws over starts, 95% Bonferroni adjustment across 16 comparisons and at least 13 agreeing signs. The two-part and three-part decompositions are algebraic identities. The choice of where to probe, how to match features and which coordinates to hold fixed remains empirical.

[Two-factor identities](Mid.lean) · [Audit](Mid.log) · [Scale and three-factor identities](Scale.lean) · [Audit](Scale.log) · [Primary comparisons](effects.csv) · [Sensitivity](sensitivity.csv) · [Plot](plot.py). O and P denote random perpendicular and diagonal, N and C original and centered.
