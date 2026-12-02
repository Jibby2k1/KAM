# E229 · Matched nonlinear Q/K learning on TinyStories

Norm-preserving SiLU on both projections reduced final held byte NLL by **0.00503 nats** against identity, with positive effects in 3 of 3 fixed seeds and a story-paired 95% interval of **[0.00223, 0.00785]**. The prespecified material gain of **0.01000 nats per byte** was missed. Key-only was the prespecified secondary contrast and reduced NLL by **0.00596 [0.00326, 0.00857]**, also positive in 3 of 3 seeds. The direct held key-only versus dual comparison spans zero.

## Final held performance and measured fit cost

| Q/K treatment | NLL, nats/byte | Byte perplexity | Bits/byte | Exact byte accuracy | Pooled training labels/s | Mean optimizer-loop time | Paired loop-time overhead | Max allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.89217 | 2.44041 | 1.28713 | 71.906% | 209,156 | 47.81 s | reference | 413.54 / 468 |
| Query only | 0.89269 | 2.44168 | 1.28787 | 71.839% | 190,000 | 52.63 s | +10.08% | 441.27 / 510 |
| Key only | 0.88621 | 2.42591 | 1.27853 | 71.942% | 192,552 | 51.94 s | +8.63% | 436.52 / 492 |
| Dual Q/K | 0.88714 | 2.42817 | 1.27987 | 72.012% | 177,995 | 56.18 s | +17.51% | 464.32 / 530 |

Held NLL averages equally over the three seeds. Perplexity exponentiates that mean, and accuracy uses the exact correct-byte totals of 70,686, 70,621, 70,722 and 70,791 out of 98,304 condition-by-seed predictions, respectively. The same 32,768 held bytes were evaluated by each fit. Dual Q/K gained 0.107 percentage points of byte accuracy over identity. The key-only gain was 0.037 points.

Each fit used 4,883 actual updates and 10,000,384 training byte targets. Pooled rates divide total labels by total synchronized optimizer-loop seconds across the three fixed seeds. Overhead averages the three within-seed loop-time ratios. The clock includes byte staging and excludes development evaluation and checkpoint I/O. Identity, query, key and dual ran through the same GPU backend. These are quality and training cost at equal exposure. A time-matched quality comparison would require a separately specified endpoint.

![Paired held byte-loss effects and measured training throughput](figures/e229-held-and-throughput.png)

| Final held NLL contrast, nats/byte | Seed 229071 | Seed 229079 | Seed 229093 | Mean | Story-paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identity − dual Q/K, primary | +0.00860 | +0.00204 | +0.00445 | +0.00503 | [0.00223, 0.00785] |
| Identity − key, secondary | +0.00844 | +0.00424 | +0.00520 | +0.00596 | [0.00326, 0.00857] |
| Identity − query | +0.00048 | −0.00141 | −0.00062 | −0.00052 | [−0.00302, 0.00192] |
| Query − dual Q/K | +0.00811 | +0.00346 | +0.00508 | +0.00555 | [0.00297, 0.00817] |
| Key − dual Q/K | +0.00015 | −0.00219 | −0.00075 | −0.00093 | [−0.00369, 0.00195] |
| Dual − query − key + identity | +0.00033 | +0.00078 | +0.00013 | +0.00041 | [−0.00311, 0.00385] |

The 8,192 bootstrap draws resample complete source stories and share draws across all four treatments and three fixed seed sets. The intervals condition on those fits and measure story sampling uncertainty. The seed-specific points show how the results varied across the three training seeds.

## Development and geometry

The 12 fits used the bank-free, 10,000,128-parameter ModernDecoder with identical initial tensors and ordered training windows within each seed. Queries, keys or both received norm-preserving SiLU after the shared Q/K/V projection. Values and causal visibility were fixed. The forced BF16 Flash SDPA path ran on an NVIDIA L4 with PyTorch 2.8.0+cu128 and CUDA 12.8. The two preassigned evaluation panels contained 256 separate complete source stories each, one 129-byte window per story. The custodian held back the final panel until the separate 84-checkpoint fit audit passed.

The seven development ages were fixed at 0, 123, 245, 489, 977, 2,442 and 4,883 updates. Relative effects changed direction: dual was ahead of identity by 0.01643 nats/byte at 245 updates, behind by 0.04322 at 489, and ahead by 0.00064 at the fixed development endpoint. Held loss was evaluated once at the same fixed age.

![Development loss and contrasts across all seven recorded ages](figures/e229-development.png)

The source qualification authenticated the historical exclusions and the 256-story count for each role. Generated L4 admission measured a worst treatment norm error of 0.268% after BF16 rounding and projected 387 seconds for the four-cell serial job. The separate generated vectors demonstrate a tied reflected key order at the E053 threshold of 15/19 and a flip above it. This fixture establishes a directional mechanism at matched vector norm. The held comparison measures learning on this specific model, corpus cut and budget.

![Generated E053 reflection fixture with the fixed key-order flip](figures/e229-generated-reflection.png)

## Scheduler receipts

| Stage | HiPerGator job | Reported terminal result |
| --- | --- | --- |
| Source qualification | 53755723 | Qualified aggregate receipt |
| Generated L4 admission | 53755724 | Passed resource and fidelity checks |
| Three fixed seed fit tasks | 53757094_0–2 | Completed, 3:34–3:46 each |
| Separate fit custody audit | 53757095 | Completed, 0:28 |
| Held custody release | 53759192 | Completed, 0:06 |
| Fixed-endpoint held scoring | 53759283 | Completed, 0:13 |

## Replay and scope

Run the standard-library replay and generated geometry witness from this directory.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_aggregate.py | diff -u receipts/replay.json -
python3 -B source/geometry_witness.py | diff -u source/generated-witness.json -
```

The replay verifies the sealed aggregate and lock digests, selected source files against the original stage manifests, matched fits and exposure, development and held denominators, exact correct counts from binary-exact accuracy fractions, loss units, all six contrasts, throughput ratios, and the frozen primary decision. The public inputs carry the sealed story intervals. Rebuilding those intervals needs the per-story losses held in custody. Rebuilding the fitted model needs the authorized historical snapshot, corpus windows, HPG launch environment and checkpoint custody.

The held aggregate SHA-256 is `b307a0365aef619faa77eda6990eaac443e14da2024c93e65492bcca31627c7f`. The source manifests retain the original entries, including cluster-local handoffs and launch wrappers outside this public copy. The package contains aggregate JSON, commitment digests, source and generated fixtures. Native story bytes, identifiers, offsets, trained weights and per-story outputs stay in custody.

Generate the static PNG and PDF figures with Matplotlib. The supplied figures were rendered with Matplotlib 3.11.2.

```sh
python3 -B plot_results.py --output-dir /path/to/new/figures
```
