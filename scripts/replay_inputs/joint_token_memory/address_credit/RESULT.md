# Training directly on useful addresses

Correct address supervision improves hard retrieval and next-token prediction on independently reserved books and Federal Register issues. The test builds on a matched model for which geometric retrieval previously trailed wider lexical. Each run uses the same 11.44M-parameter dot model, paired seed and 1,048,576 supervised next tokens. At inference all arms use the same scores, causal masking, 16 recent and eight distant addresses, and a bounded probability write. The training objective is the only changed component.

The additional loss rewards all earlier eligible positions that carry the next token whenever the original lexical bank misses that token. Some of those correct positions are outside the current shortlist. The label-shift control rotates the same number of labels within each causal age group. Across all arms with supervision there are 462,088 teaching queries and 6,562,728 teaching labels per seed. The shifted labels include 222,712 accidental true labels. These labels affect training only.

| Fresh held domain | Targets | Eligible lexical misses | NLL-only dot PPL | Shifted-label sham PPL | Correct-label PPL | Wider lexical PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight Gutenberg authors | 65,536 | 30,677 | 720.82 | 703.63 | **697.04** | 711.65 |
| Eight Federal Register issues | 65,536 | 23,630 | 365.70 | 363.28 | 361.23 | **354.38** |

Eligible misses have no correct token in the original lexical shortlist and at least one correct token somewhere in the causal candidate pool. Before viewing any fresh scores we required at least two percentage points more correct addresses and 0.002 nats/token lower loss than each control on both domains, a positive paired source-group interval, and two positive seed effects for each contrast. All four fresh comparison decisions passed.

| Domain and control | Gain in eligible recovery, pp | NLL reduction | 95% interval over sources | 95% interval over sources and seeds |
| --- | ---: | ---: | ---: | ---: |
| Books versus dot | +5.23 | +0.03354 | [0.03096, 0.03630] | [0.01375, 0.04809] |
| Books versus shifted labels | +7.03 | +0.00940 | [0.00639, 0.01218] | [−0.00768, 0.02204] |
| Issues versus dot | +4.72 | +0.01231 | [0.01012, 0.01386] | [0.00062, 0.02210] |
| Issues versus shifted labels | +6.76 | +0.00567 | [0.00245, 0.00890] | [0.00075, 0.00976] |

The matched sham also improves mean likelihood over NLL-only dot in both domains. Correct labels add recovery and a smaller additional likelihood gain over that sham. The book likelihood gain over the sham varies enough across three seeds that the joint interval contains zero. The training objective changes the decoder as well as the memory scores. Relative to NLL-only dot, disabling both memory reads reveals a larger cropped-decoder gain, 0.06375 and 0.04412 nats/token, than the final improvements. Relative to the shifted objective, the mean cropped gains are only 0.00359 and 0.00312. At fixed gate and candidate set, removing equal amounts of vote from correct positions versus wrong positions worsens loss by 0.17747 and 0.19701 nats per edited token in the correct-label arm. This identifies a live causal effect on edited tokens, while the training-level contrasts combine changes to the decoder and the read.

The data were locked to distinct authors and new issue dates through December 4, 2026. The exact audit looked for repeated 32-token target prefixes across 12,710,400 previously scored or exposed positions. This establishes split disjointness by recorded source and at the measured prefix grain. Wider source membership in the original web corpus is unknown.

The independently trained wider lexical reference remains important. Correct supervision saves 0.02074 nats/token in mean book loss versus wider lexical [−0.00651, 0.05261 with source-and-seed resampling] and loses 0.01915 on regulatory issues [−0.03053, −0.00938 as signed gain]. It recovers more eligible lexical misses on both panels by 8.17 and 5.63 points. Wider lexical still has substantially better overall coverage on the issues. The registered advancement supports the direct objective within dot retrieval. Stronger claims over the lexical architecture need further evidence.

## Centering finds more tokens and still loses likelihood

A separate frozen checkpoint ablation finds that removing a mean query direction increases novel coverage but worsens validation likelihood. It loses correct addresses on fewer positions than it gains. The losses cost more per position. Holding the original write gate fixed preserves that result. [Paired mechanism, example, and Lean verification](centered/RESULT.md)

A finite calculation with one symmetrically corrupted label gives the exact noise threshold where ordering by clean marginal probability is erased. Below the threshold the noisier marginals preserve every strict ordering. Uniform corruption is a mathematical model. The age-shifted sham in this experiment is deterministic and preserves temporal eligibility. [Checked proof](SymmetricAddressNoise.lean)

[Protocols and replay](REPLAY.md)

## What changed in the hard shortlist as training progressed

On the same 32 previously scored web hosts at five checkpoint ages, direct credit increases final recovery when a correct token is available but lexical misses it. It recovers 39.53% of 1,156 near opportunities per seed, versus 32.87% for ordinary dot and 30.94% for shifted labels. It recovers 16.23% of 1,631 distant opportunities, versus 11.55% and 10.63%. For direct credit versus ordinary dot, the paired source-and-seed recovery gain is +6.66 points [3.34, 9.78] near and +4.68 [1.64, 8.11] far. All three seeds agree on direction.

The score threshold compares the highest correct score with the score of the kth highest wrong candidate, with the quota k fixed by the near or distant slots. The positive objective improves the fraction of opportunities that cross the hard boundary. Its mean finite gap can still be more negative than the sham, because the mean also weights negative gaps by their magnitude. The three arms share the same initialization, but ties occur at different rates in the BF16 diagnostic. The recorded strict, tied and guaranteed events exactly bracket actual recovery. Key effective covariance dimension remains close to one or two across the trained arms. The descriptive probe therefore separates recovery gains from globally expanding the embedding dimension.

[Checkpoint protocol](RANK_GEOMETRY.md) · [Trajectory figure](https://www.raulv.dev/KAM/research-archive.html#address-hard-rank)
