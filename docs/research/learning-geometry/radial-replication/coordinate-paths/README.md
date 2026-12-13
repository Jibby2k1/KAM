# Where a readable coordinate goes

On six early CPU fits, the second block’s shortcut carried most of the response to erasing a marker coordinate. Editing only that path produced 95.1–100.9% of the full output divergence. Editing attention alone produced 0.13–2.09%. These are ratios of means over 64 positions per condition. No accuracy gain follows from the path attribution.

![Sensitivity of the reader direction and skip contribution](paths.png)

The skip connection also dominates in the other directions. The more distinctive finding is that the reader direction is unusually sensitive. The ratio of pooled sensitivity to the perpendicular mean ranged from **12.7–13.1× for baseline, 17.4–18.8× with the explicit marker and 25.0–26.9× with training-only supervision**. These are descriptive comparisons on one paired training start. They do not identify an advantage of radial attention.

[Explore all 48 interventions](https://www.raulv.dev/KAM/results.html#coordinate-paths) · [Differential shares](shares.csv) · [Finite edits](finite.csv) · [Perpendicular control](control.csv) · [Sign and centering checks](sign/README.md)

## Follow the signal

The input rule combines some adjacent embeddings. A linear reader trained on the output of the first block estimates when this happened. We use the centered reader direction in [whitened coordinates](../coordinate-controls/README.md). All edits concern one position at the input to the second block. This cannot tell us which first-block operations created the representation.

Write the second block's first addition as h + A(h), holding its other positions fixed. Let R denote everything after that addition. For the original vector h and its edited counterpart h′, evaluate all four combinations of R with h or h′ as the shortcut and A(h) or A(h′) as the attention input to the addition. Compare each output distribution to the original using KL(original ‖ edited). This intervention measures movement of model probabilities without consulting the answer.

For skip-only cost S, attention-only cost A and joint cost J, allocating the interaction equally gives the shortcut a contribution (S + J − A) / 2. Divide by J to get the two-route Shapley share. These shares ranged from 96.7% to 99.8%. A skip-only ratio S/J above 100% means another change partly offsets the skip intervention. The ratios do not have to add to one.

## Infinitesimal check

The five paths are the shortcut, the query, the current key in the dot product, the key norm term in radial attention and the value. The feedforward and output layers act on all five. For the radial score q·k − ½‖k‖², varying the key contributes q·dk − k·dk before attention scaling. Holding the probabilities fixed for the value term and differentiating them for the other attention terms separates these effects.

Let gᵢ be each path's directional logit change after subtracting its model-weighted mean. Then g = Σgᵢ. The sensitivity is E[g²]. We assign path i the signed contribution E[gᵢg], summed over sites and divided by the summed sensitivity. This includes the interaction terms and adds to one. Negative entries indicate cancellation. The [matrix](pairs.csv) reports the pairwise products. The shortcut accounts for 96.6–100.6% by this convention. The radial key-norm derivative at the edited site is small here. Its forward effect on the original attention pattern, including prior keys, is still present.

The [perpendicular comparison](COMPARISON.md) computes the exact spherical mean of a quadratic form in the perpendicular subspace by subtracting its value on the reader from its trace and dividing by 191. It gives a shortcut share of 89.2–98.9%. The ordering of the shortcut and attention paths therefore has limited specificity. Ratios of pooled sensitivities have a different denominator from the earlier medians over sampled controls.

## Scope and checks

We used 64 article windows per source (XSum and arXiv), two decoders and three training conditions, reusing the same articles at zero-based position 95. Training stopped at 128 updates for the CPU pilot. The 768 measurements reuse six fits. They are not independent draws. The finite and perpendicular checks followed initial derivative results. No evidence here determines whether forcing the model to learn the coordinate is beneficial.

The first numerical fixture varied the shortcut about the wrong operating point. The corrected check holds the actual attention output fixed. Across five routes at each site the largest absolute derivative error was below 1.1e−9 at a symmetric step of 1e−5. The summed response reproduces the full automatic derivative sensitivity. Native original logits and joint-edit KL were checked independently. The full state cache and target-level measurements are outside this aggregate release. See the [derivative calculation](routes.py), [finite intervention](finite.py) and [trace control](complement.py).
