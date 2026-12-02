# Cross-type rankings keep improving after the design reaches full rank

The exact score design reached rank 144 at **one cross-type pair per query** in every seed. The fitted rank-three readout reached **85.90%** cross-type pair accuracy at that dose and **97.43%** at six pairs per query. The increase was **11.53 percentage points**, with conditional 95% interval **[5.19, 15.89]** and a positive effect in four of five paired seeds. The primary gate passed. Complete-query accuracy rose by **31.15 points** [13.54, 44.38].

| Cross-type pairs per query | Exact design rank in each seed | Rank-three cross pair | Rank-three all six cross pairs | Full-width cross pair | Rank-three within-type pair |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 72 | 50.00% | 6.04% | 49.67% | 97.81% |
| 1 | 144 | 85.90% | 54.69% | 78.06% | 96.84% |
| 2 | 144 | 96.49% | 80.63% | 84.58% | 97.59% |
| 4 | 144 | 97.07% | 83.65% | 91.15% | 97.74% |
| 6 | 144 | 97.43% | 85.83% | 93.61% | 97.29% |

Each pair counts only when both candidate orders are correct. A complete query requires all six held pairs with both orders. Pooling across five paired seeds and two gauges gave non-decreasing cross-type means for both readouts. The factorized pair gain was **+35.90 points** [31.42, 42.22] from zero to one and **+10.59 points** [4.81, 14.67] from one to two. The two later adjacent intervals overlapped zero, and some individual seeds decreased. Six versus zero passed the supporting gate at **+47.43 points** [46.51, 48.21], with five favorable seeds. The full-width companion gained **15.56 points** [13.65, 17.50] from the first full-rank dose to six. The comparison is within each solver across exposure doses.

At every dose there were 1,152 training candidate pairs, 2,304 mirrored presentations and 24 observed candidate atoms for every query and key. Cross observations were nested and replaced matching counts of diagonal observations. The common diagonal validation and both held roles reused no exact query–key edge from any fit. The study kept all 50 binary64 model selections sealed before generating held rows. The five reference seeds differed from E416. The full CPU application took 10.99 seconds on one thread.

The zero-dose gauges had identical fit and validation observations, bit-identical learned coefficients and cross-type predictions and opposite true cross-type signs. The factorized readout averaged exactly chance across gauges. Raw dot tied on all cross-type inputs and the known teacher was perfect. The full-width zero-dose solver produced cross margins with absolute maxima up to 6.43 × 10⁻⁶, above the original 10⁻⁹ tie cutoff. Its blocked sign percentages remain a numerical diagnostic. The exact two-world cap and both positive-dose contrasts are unaffected. The audit independently reproduces the 664 correct-pair-trial and 299 complete-query-trial increases for the factorized primary contrast.

This result concerns exposure of strict comparisons in a fixed generated geometry. The real-score design rank is an exact statement about access to scalar scores. The training labels give signs only, as the exact E418 cone audit and Lean theorem separate. Later cross exposure can improve ranking while the real-score design rank remains constant. The matched design reallocates pairs from within-type to cross-type with fixed total exposure. The conditional interval reuses each seed's key codebook and does not establish a native text retrieval effect.

## Exact receipts

- Protocol `cccee0c943a22b7747807092f083857b1c49a4fc022ed057b518ac39c3af66a6`.
- Frozen full source `a20f70da7e8e89a4ca8b4fd4e5efe1d9e9df6e20206d0e79581055ab1485d073`.
- Before-held 50-cell fit seal `30bef9549f0a311f019927eef9cb11950ca8e81a90de555edc16af861ac41d62`.
- Full reference aggregate `934e103ff10b8038c644382eba9a55a0f4f32cdc4b527122b87b7b2a973a6055`.
- Independent no-refit audit `0f3373f9fa363dd1ac487ec430cb8deb0bc33efb7b5b1c7d61b8a4927d54c588`.
- Toy aggregate `1e3af5f1d330269dfdc61844c88f5c0ce0aba87b57b8f8c29f45ea508b6aa75b`. It has distinct registered sizes and no research gate.
- Bipartite score gauge Lean source `439da52b3ae8111a92f07bb358aa4ca1275962d1897e0ae6f99fde257d010054`. Ranking sign cone Lean source `8f741c28b8b2948de44e42147401961f0f284c29699915df33ba9b54212d523b`.

## Independent HiPerGator CPU replay

Job **53853359** completed in 63 scheduler seconds. The frozen source SHA is byte-identical to the local qualification. With PyTorch 2.8.0 and NumPy 2.3.2, both rank-three estimates and intervals reproduce exactly, as does the full-width estimate from the first full-rank dose to dose six. The secondary full-width contrast against zero differs at the numerical tie boundary. [Aggregate](hpg-cpu-v1/aggregate.safe.json) · [Scheduler receipt](hpg-cpu-v1/scheduling.txt)
