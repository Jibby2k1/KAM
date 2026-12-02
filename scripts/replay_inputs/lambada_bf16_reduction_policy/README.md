# E198 · Keep BF16 and restrict the reduction path

On one HiPerGator RTX PRO 6000, the default flag reproduces the E192 projection counts exactly. Disabling reduced-precision reductions changes far fewer cross-width K and V coordinates. K and V still differ in every one of 27 width-only comparisons, so the registered bitwise repair gates fail. Q stays exact across widths within either flag setting.

| Operator | Default changed coordinates | Restricted changed coordinates | Compared coordinates |
| --- | ---: | ---: | ---: |
| Q | 0 | 0 | 15,261,696 |
| K | 949,533 | 1,419 | 3,815,424 |
| V | 2,022,618 | 6,912 | 3,815,424 |

The largest K difference drops from **0.0625** to **0.015625**. With the same compact layout, the restricted and stock K/V results match. With the same native layout, the flag changes K/V, and it changes **4,168,524** Q coordinates at each tested layout. Compatibility with the original numerical reader therefore requires its own check. [Generated aggregate](receipts/gpu-summary.json) · [Pinned backend flag behavior](overlay/PROTOCOL_E198.md)

The three isolated compact K median ratios for restricted versus default BF16 range from **0.9995× to 1.0027×** under paired CUDA events. Native-shape K ratios range from **1.0296× to 1.0385×**. GPU **53745425** completes in **0:34**. A separate test is required to establish whole-reader output fidelity and any application speed. [Slurm receipt](receipts/slurm-accounting.txt)

Use this overlay with the unchanged E192 source to materialize the full stage. The pin named as E192's historical summary is the same public aggregate.

```sh
shasum -a 256 -c SHA256SUMS
mkdir "$FRESH_STAGE"
cp -R ../lambada_projection_shape_audit/source/. "$FRESH_STAGE/"
cp -R overlay/. "$FRESH_STAGE/"
(cd "$FRESH_STAGE" && shasum -a 256 -c E198_STAGE.sha256)
python3.11 -B "$FRESH_STAGE/summarize_reduction.py" --run "$PWD/receipts" \
  --terminal-sha 6c5778b33d019ed281d029ad2bf6257c2b2358134296ace77165b7706952bb22 \
  --output "$FRESH_SUMMARY"
cmp "$FRESH_SUMMARY" receipts/gpu-summary.json
```
