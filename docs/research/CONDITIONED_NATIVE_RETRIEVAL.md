# Does conditioning a second retrieval step recover additional evidence?

The blind four-passage selector found the first annotated hop on 74.14% of intact contexts, yet only 7.76% of complete cases kept all support. Use the published 116 native pools as a follow-up diagnostic. Retain the first BM25 result as the anchor and rerank the remaining candidates at the same four-passage budget. Compare with the exact locked blind result for every question before scoring the new route. [Native blind coverage](COMPACT_RETRIEVE_READ.md#frozen-cpu-retrieval)

The second retrieval step adds at most eight train-IDF-weighted anchor cues that occur in another candidate. Fuse the direct and anchor-cue reciprocal ranks. An optional bonus uses a visible candidate title mentioned in the other excerpt. Choose both weights on the earlier disjoint MuSiQue fitting pool by all-support retention, then by joint recovery of the first two hops. Score the previously frozen 116 test pools after selecting this pair of weights. Use the same width cap and the same 3,430 train-only documents. Report first hop, second hop, both hops and all required support; also stratify by whether the first hop includes a visible link to the second title.

Predefine a useful diagnostic effect of +5 points in full support retention with a positive paired family interval. This is a fixed-pool CPU retrieval experiment. The two-step route scores the already frozen natural candidate pools rather than searching the corpus, and no generator outcome enters selection.

## Held-out result

Job 53314073 selected anchor-cue rank weight 1.0 and title-link bonus 0.04 on 128 disjoint fit questions. Frozen blind first-hop and complete-support results reproduced all 116 original rows. With four slots, the conditioned selector increased all-support retention from **7.76% to 24.14%**, +16.38 points [9.65, 23.68], meeting the diagnostic gate. The first two hops were both present on 12.07% versus 33.62%. First-hop recall changed from 74.14% to 71.55%.

| Native intact subset | Questions | Blind all-support | Conditioned all-support | Difference and paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All | 116 | 7.76% | 24.14% | +16.38 [9.65, 23.68] |
| Two hops | 58 | 15.52% | 43.10% | +27.59 [15.79, 40.00] |
| Three hops | 58 | 0.00% | 5.17% | +5.17 [0.00, 11.11] |
| Visible forward title link | 33 | 6.06% | 42.42% | +36.36 [21.21, 52.94] |
| No visible forward title link | 83 | 8.43% | 16.87% | +8.43 [2.30, 15.29] |

CPU selector time on intact held-out pools had median 2.12 ms and p95 2.73 ms after capping each passage. The contrast is plausible as a source association effect because gain is largest when a visible title connects the hops. The three-hop result still leaves most complete evidence sets unrecovered. [Numeric certificate and cases](../../results/general_benchmarks_evidence_loss/conditioned-native-retrieval.json)
