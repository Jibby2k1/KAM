# An explicit mix indicator helps most clearly on arXiv

**The common criterion failed.** Both decoders lowered mean next-token loss on both opened panels by learning a single vector that marks when the input combines two token embeddings. On arXiv both beat both controls under the registered rule. On XSum dot won only seven of nine starts against each control, and the radial interval against baseline included zero. Five of eight contrasts passed. These panels were used in earlier work.

![Paired loss savings and event breakdown](effects.png)

The baseline already mixed the current and preceding token when the span rule fired. The indicator adds 192 trainable values to 1,711,806 parameters. The sham adds the same capacity and matches activation frequency at every position by source with randomly assigned rows. All three share the same immediate mixing rule, initial decoder, training order and 1,024 updates.

| Decoder and panel | Baseline → flag perplexity | Top-one accuracy (%) | Saved vs baseline | Saved vs sham |
|---|---:|---:|---:|---:|
| Dot · XSum | 165.60 → 163.91 | 14.654 → 14.687 | 10.24 [3.62, 16.04] · 7/9 | 9.05 [2.82, 14.07] · 7/9 |
| Dot · arXiv | 159.53 → 157.21 | 16.302 → 16.337 | 14.64 [6.33, 20.51] · 8/9 | 14.19 [5.21, 20.47] · 8/9 |
| Radial · XSum | 161.44 → 160.66 | 14.928 → 14.917 | 4.85 [−1.40, 9.82] · 8/9 | 6.80 [3.25, 11.04] · 9/9 |
| Radial · arXiv | 159.10 → 156.92 | 16.320 → 16.352 | 13.83 [6.99, 18.79] · 8/9 | 14.10 [7.58, 18.81] · 8/9 |

Savings are millinats per target, control minus flag. Intervals use 40,000 paired crossed draws of nine starts and 64 contiguous window blocks with two-sided Bonferroni correction over eight contrasts. Each contrast required a positive lower limit and at least eight wins. Each panel has 307,200 targets per start. The intervals quantify variation under this block scheme.

## What changed?

The flag is determined by the prefix, so conditioning on it cannot reduce the true entropy given the complete prefix. It can make an existing distinction easier for this finite decoder to learn. Perplexity fell about 1.4% on arXiv while top-one accuracy moved by less than 0.04 percentage points. The most pronounced arXiv savings arose where **both the previous and current mix were off**, roughly 20 millinats in both decoders. A flag applied at the present token cannot directly explain those positions. Earlier context and altered learned weights remain possible explanations. The sham preserves marginal rates but breaks runs. No evidence here establishes a radial-specific advantage.

[Protocol](PLAN.md) · [Scores and slices](scores.csv) · [All contrasts](contrasts.json) · [Follow-up removal](../history/REPORT.md)
