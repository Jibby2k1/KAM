# Which layer benefits from signed training?

Allowing negative current-token weights in layer two during training saved 4.48–6.37 millinats per target across both widths and both scoring rules. The layer-one effect remained unresolved. With only one layer allowed to subtract, layer two won on both loss and rank at width 192. At width 384 it won on loss while the rank comparison remained uncertain.

![Loss effects of changing each layer during training](intervals.png)

## Reading the experiment

We reused the [width study](../width-transfer/README.md) and added 192 mixed-layer fits. We trained both layers with signed weights, neither, only the first, or only the second. All four conditions used the same clamp at evaluation. With six initializations, four orderings, two widths and dot and radial heads, we evaluated 384 fits on the same 1,024 PNNL report descriptions. The new fits used 10,892 L4 seconds across 24 jobs. This is a follow-up on an opened panel.

The first two rows of the plot show the gain from allowing a layer to subtract, averaging over both settings of the other layer. The third compares the two single-layer options. These are different questions. For example, at width 384 with dot attention the first and second layers contributed 0.581 and 6.367 millinats on average. Their sum gives the entire 6.948 millinat gain. Their difference gives −5.786 for first-only versus second-only. This arithmetic holds by construction even if the layers interact.

In the [plan](PLAN.md), early and late mean layer one and layer two. Timing means first-only versus second-only, positive for layer one. Only means first-only versus neither. The interaction tests whether the contribution changes with the other layer.  Each decision requires both metrics. This is a diagnostic on previously evaluated documents.

| Contrast | Loss saving in millinats [adjusted interval] | Log rank saving × 1000 [adjusted interval] | Decision |
|---|---:|---:|---|
| 192-dot-early | 0.289 [-0.902, 1.902] | 0.211 [-0.545, 1.007] | unresolved |
| 192-dot-late | 6.303 [4.299, 9.590] | 2.644 [1.736, 3.833] | positive |
| 192-dot-interaction | -0.165 [-0.401, 0.112] | -0.008 [-0.428, 0.452] | unresolved |
| 192-dot-only | 0.207 [-1.027, 1.939] | 0.207 [-0.639, 1.090] | unresolved |
| 192-dot-timing | -6.014 [-10.127, -3.093] | -2.434 [-3.858, -1.207] | negative |
| 192-radial-early | 0.307 [-0.540, 1.502] | 0.119 [-0.451, 0.736] | unresolved |
| 192-radial-late | 4.484 [2.031, 7.021] | 1.865 [0.869, 2.819] | positive |
| 192-radial-interaction | -0.095 [-0.345, 0.137] | 0.033 [-0.366, 0.395] | unresolved |
| 192-radial-only | 0.259 [-0.601, 1.421] | 0.136 [-0.493, 0.774] | unresolved |
| 192-radial-timing | -4.177 [-7.326, -0.811] | -1.746 [-2.884, -0.353] | negative |
| 384-dot-early | 0.581 [-0.399, 1.608] | 1.041 [0.289, 1.815] | unresolved |
| 384-dot-late | 6.367 [4.124, 8.680] | 2.410 [1.244, 3.611] | positive |
| 384-dot-interaction | -0.152 [-0.531, 0.361] | 0.044 [-0.520, 0.606] | unresolved |
| 384-dot-only | 0.505 [-0.507, 1.623] | 1.063 [0.299, 1.930] | unresolved |
| 384-dot-timing | -5.786 [-8.426, -3.101] | -1.368 [-2.804, 0.080] | unresolved |
| 384-radial-early | 0.341 [-0.775, 1.324] | 1.010 [0.265, 1.735] | unresolved |
| 384-radial-late | 5.001 [3.076, 6.893] | 1.775 [0.827, 2.628] | positive |
| 384-radial-interaction | -0.074 [-0.331, 0.164] | 0.058 [-0.470, 0.563] | unresolved |
| 384-radial-only | 0.304 [-0.834, 1.291] | 1.039 [0.248, 1.833] | unresolved |
| 384-radial-timing | -4.660 [-6.704, -2.755] | -0.765 [-1.946, 0.445] | unresolved |

[Absolute scores](scores.csv) · [Paired tests](tests.csv)

The 40 adjusted tests use loss and log rank together. Frequency alone did not establish which layer mattered. The intervention supports a role for layer two in these two-layer decoders. It cannot identify a unique circuit, separate depth from proximity to the output, or establish that the first layer can be removed safely.

[Independent verification](audit.log) · [Training-pass experiment](pass/README.md) · [Geometry of the clamp](proof/README.md) · [Exact next-token identity](proof/TOKEN.md)

The two studies use different evaluation panels. Absolute losses should only be compared within a study. Aggregate scores and analysis code accompany this report. Full reproduction requires the private data windows and job archives.
