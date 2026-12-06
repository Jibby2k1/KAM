# Fresh-source transfer and a frozen query-direction intervention

At 1,048,576 supervised training tokens per fit, all four joint memory arms achieve lower perplexity than both dense controls on each fresh panel. The preregistered geometric dot claim fails. Dot misses the improvement threshold against wider lexical in both domains. The wider lexical advantage is clear on new regulatory issues, and the new-book ordering remains uncertain.

| Inference design | Books PPL | Federal Register PPL |
| --- | ---: | ---: |
| Wider lexical | 757.52 | **361.57** |
| Dot | 759.50 | 371.51 |
| SiLU | 757.30 | 372.89 |
| Squared-coordinate product | **757.05** | 371.93 |
| Dense, 256 input positions | 1,128.52 | 1,833.09 |
| Dense, 1,023 input positions | 1,119.76 | 1,863.09 |

Each panel has 65,536 next-token targets, with 128 targets per window and eight groups. The groups are unseen authors within the study roster and unused Federal Register issue dates through November 2026. Each arm ran the same three seeds with a shared supervised exposure hash and tied decoder initialization within seed. Both dense controls have about 11.43M parameters and the four memory arms have about 11.44M. The input objects, exact 32-token prefix audit and checkpoint manifests were sealed before scoring. Original web corpus membership outside the exact audit is unknown.

Dot reduces loss versus dense 256 by 0.39600 [0.33321, 0.46378] nats/token on books and 1.59618 [1.46472, 1.79705] on the issues. The corresponding dot reductions against wider lexical are −0.00261 [−0.01642, +0.01436] and −0.02711 [−0.03546, −0.01867]. These intervals resample source groups and paired seeds. The registered advancement decisions use the source-group intervals, the 0.002 margin and the seed signs. All geometric variants are close on books, and no geometric contrast establishes a nonlinear advantage across both domains. This comparison matches target exposure and decoder initialization. The joint memory designs spend more optimizer time per fit, and equal-compute comparisons remain open. A 1,023-position reference also incurs different context computation.

The frozen correct-versus-wrong vote intervention raises loss when correct geometric votes are removed. Dot has a mean conditional edit penalty of 0.1861 nats on books and 0.2362 on the issues, at fixed gates and mass. Dot also supplies more novel correct tokens than wider lexical on both domains, while recovering fewer correct tokens overall. The full likelihood difference depends on both the learned decoder and the active memory.

## What the common query direction does

On the separate previously scored FineWeb-Edu probe, form the mean unit query from 32 other development windows and decompose each frozen dot score into the key's alignment with that mean plus the query-specific residual. The query residual alone recovers 16.16% of lexical misses, versus 15.13% for the full score, 12.78% for the common direction alone, 14.73% averaged over four equal-norm random removals, and 13.88% after shifting selected addresses inside each causal age group. The comparison holds the 16 recent and eight distant slots fixed. There are 3,281 lexical misses out of 4,096 tested targets from 32 held web hosts, with one window per host.

Removing the mean improves recovery by +1.04 percentage points versus full dot [0.13, 1.96] and +1.44 points versus mean sham [0.44, 2.40], with source-and-seed resampling. All three paired seeds agree in direction for both comparisons. The BF16 score reference changes recovery by −0.19 points versus the float64 decomposition [−0.62, +0.24]. This experiment reranks frozen candidates on reopened web text. It leaves open whether a centered selector improves held likelihood or transfers to other sources.

[Frozen source roster](SOURCES.tsv) · [Protocol](PROTOCOL.md) · [Aggregate and geometry replay](../REPLAY.md)
