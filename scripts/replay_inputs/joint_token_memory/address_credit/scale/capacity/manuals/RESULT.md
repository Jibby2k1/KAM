# Address supervision transfers to held Rust and Go documentation

Two small decoders trained on the same 12,582,912 targets improved on held Rust and Go documentation when trained with correct memory addresses. The registered likelihood and retrieval gains cleared both NLL-only dot and age-shifted labels at both widths. Of the variants compared, the positive-label model and dot control have the same normalized dot-product memory at inference. The comparison measures the training objective.

Each project has 18,432 scored next tokens in 12 documents. Every scored 32-token prefix was screened for exact overlap with the earlier and current capacity tapes and with other selected scored prefixes. The eligible-recovery denominator is 5,090 Rust targets and 5,814 Go targets, each present among the causal candidates and missed by the exact lexical cache. The wide lexical control can also return an eligible target. The dense controls have no explicit selected-token recovery mechanism.

| Project | Width | Correct-label PPL | Dot PPL | Shifted-label PPL | Correct-label recovery | Dot recovery | Shifted-label recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rust | 192 | 121.74 | 128.21 | 126.77 | 36.40% | 29.55% | 27.20% |
| Rust | 288 | 118.51 | 123.75 | 127.39 | 36.97% | 30.25% | 27.42% |
| Go | 192 | 216.93 | 231.66 | 235.61 | 38.91% | 30.97% | 28.11% |
| Go | 288 | 211.14 | 224.89 | 236.76 | 39.29% | 31.13% | 27.94% |

The intervals below pair and resample documents and seeds. Positive values favor correct labels. Geometric read measures the incremental effect of enabling that route after the lexical read, relative to the same intervention on each fitted dot control.

| Project | Width | NLL gain over dot | Geometric read gain over dot | Eligible recovery gain over dot |
|---|---:|---:|---:|---:|
| Rust | 192 | 0.05175 [0.03127, 0.07476] | 0.02535 [0.01642, 0.03503] | 6.85 [5.64, 8.12] pp |
| Rust | 288 | 0.04327 [0.01780, 0.06474] | 0.02702 [0.01444, 0.03950] | 6.72 [4.88, 8.38] pp |
| Go | 192 | 0.06569 [0.04759, 0.08245] | 0.03430 [0.02006, 0.05125] | 7.93 [6.89, 8.94] pp |
| Go | 288 | 0.06306 [0.01718, 0.11450] | 0.02890 [0.00775, 0.05164] | 8.16 [6.37, 10.27] pp |

On these technical texts the geometric-read increment over dot has a positive interval in every panel. The two-width FineWeb-Edu test left this increment unresolved. The read measurement is a fixed-checkpoint intervention with lexical memory enabled. It cannot assign the gain to a unique learned component across independently trained systems. At width 288, the sum of both live-read increments has a joint interval crossing zero for each project.

There are 12,983 exactly version-novel Rust prefixes and 98 Go prefixes under the documented earlier-snapshot screen. The Go result mostly concerns text that also occurs in the earlier documentation snapshot. “Version novel” uses exact 32-token prefixes and does not establish semantic novelty or exclude exposure of shorter spans. These are ordinary language likelihood and retrieval tests on two technical publishers. Coding task accuracy and transfer to other genres remain separate questions.

All twelve GPU scorer tasks in HPG array 54426929 completed. The aggregate includes all six controls or training arms, both widths, the three seeds, both kinds of resampling and the version strata. Public release contains only aggregate measurements.

- [Frozen protocol](PROTOCOL.md)
- [Aggregate results](summary.json)
