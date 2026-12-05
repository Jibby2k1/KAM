# Three-factor retrieval benefits from an odd nonlinear term

With three factors in the query, the shifted odd correction gained **12.21 percentage points** of held learning-curve area over ordinary SiLU, with a paired 95% interval of **[6.48, 19.69]**. All eight differences were positive. The contrast reverses when the third factor enters the key, where the correction trails SiLU by **4.55 points [1.52, 8.02]**. Each point requires the correct candidate in all 16 reflected views of a family. [Prospective protocol](PROTOCOL.md) · [Interactive factor slices and hidden directions](https://www.raulv.dev/KAM/three-factor-geometry.html)

| Fixed-query head | All factors in query | Third factor in key |
| --- | ---: | ---: |
| Affine | 0 / 1,728 | 0 / 1,728 |
| Ordinary SiLU | 0 / 1,728 | 1,728 / 1,728 |
| Shifted odd correction | 1,121 / 1,728 (64.87%) | 1,726 / 1,728 (99.88%) |
| Cubic control | 1,726 / 1,728 (99.88%) | 1,402 / 1,728 (81.13%) |

The table uses update 512 and the held composition panel. The normalized curve area equally weights intervals in log₂ updates. Its ordinary SiLU versus shifted correction loss difference, corrected minus ordinary, is **−0.123 [−0.157, −0.092] nats** with all factors in the query and **+0.023 [0.008, 0.037]** in the split placement. At the final age under doubled nuisance, the colocated shifted correction succeeds on **60.07%** and the cubic control on **96.70%**. The eight fixed fits retain the same parameters, rotating data chart, initial weights, ordered draws and four-term computation graph. Bootstrap draws resample whole paired fit seeds from this eight-seed experiment. [Individual trajectories and loss](held.safe.json.gz)

![Matched learning curves and a fixed-weight odd-feature intervention](../../../docs/demo/media/three-factor-learning.png)

[Vector figure](../../../docs/demo/media/three-factor-learning.pdf)

## What the fixed weights do

If the input is reflected, the right candidate changes because the product has three factors. An ordinary bias-free one-layer SiLU maps the difference between opposite inputs to its linear part. Four positive-product representatives balance about the origin, including their nuisance coordinates. A linear odd part cannot point toward the correct answer at all four. The signed label moment also cancels at the zero outward start on the full groups. In exact arithmetic, the ordinary and affine objectives have zero first gradient there, while the tested odd nonlinear corrections can have a nonzero signal. Moving a factor to the key leaves two factors in the query, so ordinary SiLU's even curvature can supply the remaining interaction. [Lean proof and exact product witnesses](ThreeFactorParity.lean)

At update 512 with all three factors in the query, removing the new odd term from the **same learned weights** drops strict accuracy to zero in both modified arms. Using the shifted odd term alone solves **1,214 / 1,728 (70.25%)**, while the cubic term alone solves **all 1,728**. Taking the whole score’s odd part across reflected inputs solves **1,587 / 1,728 (91.84%)** with the shifted correction. At two times the nuisance, the isolated shifted and cubic terms retain **67.42%** and **98.44%**. These are interventions on the fitted score in this generated task. They leave open whether a natural input presents the same factor geometry.

## The learned score does not have exactly the target's shape

The reference cube has four disconnected regions for each candidate sign. At the final checkpoint, **all eight** cubic fits correctly score the eight reference centers with all factors in the query. At the strict sign threshold, their four centers of each sign nevertheless lie in one connected region. Raising the threshold to **0.20 times the score RMS** separates all four centers of each sign in every fit on both meshes. The highest merging bridge in each noise-free cubic field has median normalized score **0.102**, ranging from **0.051 to 0.128** across fits. For the shifted correction the corresponding median is **0.697**, and its centers remain connected at the tested 0.20 threshold. When ordinary SiLU receives the third factor through the key, the exact component count at zero depends on the mesh in four fits and stabilizes at four per sign at 0.05 RMS in the noise-free slices.

These are connected components on a sampled three-coordinate slice with the other nine coordinates fixed. They measure how the head's candidate score organizes this controlled factor space. The browser shows the actual fitted score on slices across six saved ages and the learned hidden directions in the same coordinate chart. The near-perfect discrete held accuracy and the low-confidence bridges describe different properties of the same score. [Geometry registration](GEOMETRY.md) · [Full connectivity and merge data](topology.safe.json.gz) · [Interactive visual](https://www.raulv.dev/KAM/three-factor-geometry.html#atlas)

## Replay

The two independent CPU fits commit the same checkpoint ledger and the same held and geometry bytes. The published ledger was constructed with PyTorch 2.10.0. The replay uses NumPy 2.x for its learning-curve integral. An independent PyTorch 2.15.0 and NumPy 2.5.5 replay has a different ledger hash, with identical paired strict-area differences and paired NLL-area differences within 0.000001 nats. Run the earlier [fixture](fixture.py), then the fit and held commands below in a fresh protected directory. None of the source families or results depends on a live HiPerGator session.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -BWerror run.py fit "$CHECKPOINTS"
python -BWerror run.py held "$CHECKPOINTS" "$FIT_SHA256" held.safe.json
python -BWerror topology.py "$CHECKPOINTS" "$FIT_SHA256" topology.safe.json atlas.json
```

| Receipt | SHA-256 |
| --- | --- |
| Fit lock | `f0d527ac87598311dffb68f868a7d0c8861c2fdb917d432fbb7239ce26d0c253` |
| Held JSON before compression | `838c90bd1291f1934bab72c161bc534831e472137a9283031526d5a84af125d2` |
| Geometry JSON before compression | `70f869c6abf1e9b7f2d54f208dfa506ed0ea6a7d70ea9e555fe917fffe144b6e` |
| Browser atlas JSON | `994a31d536cc6dc359934ee6988c682b1a0d9b18ffddeab25764fe3832420253` |
