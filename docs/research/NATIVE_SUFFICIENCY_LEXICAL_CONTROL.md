# Lexical evidence for native answerability

The 116 disjoint MuSiQue-Full evaluation pairs contain measurable evidence cues. Fit a regularized logistic scorer using the same 128 native fitting pairs, with statistics drawn only from the 2,391 unique fitting documents. The CPU job used the 20 visible passages in each publisher version, each truncated at the same 160-token point as the neural inputs. The supplementary passages are shared within each pair. Train the classifier on individual complete and incomplete contexts, then score single contexts and within-question rank separately.

| Features | Balanced accuracy | Correct rejection | Complete context ranked higher | Earlier premise missing, rank |
| --- | ---: | ---: | ---: | ---: |
| Document length and text shape | 50.86% | 29.31% | 60.34% | 43.33% |
| Add BM25 and question coverage | 56.03% | 43.10% | 77.59% | 73.33% |
| Add native title links | 61.64% | 56.03% | 75.00% | 76.67% |
| Protected 8K direct native fit | 39.37% | 21.26% | 52.59% | See matched neural report |

The BM25-and-coverage rank was 25.00 points above the three-seed 8K protected fit on these same questions, with a family-paired 95% interval [16.35, 33.47]. It was 27.30 points above the matched warm control [17.76, 36.61]. In the 30 earlier-only cases its rank was 73.33%, with a family interval [56.24, 87.88]. Adding title links improved single-context balanced accuracy and reduced within-pair rank slightly. The paired publisher versions can differ in non-support passages. Exact one-support deletion remains the tighter intervention for evidence dependence.

CPU jobs 53292541 and 53293133 were recorded. The first stopped at import. The repaired metrics library preserves the previous neural summary byte for byte. [Lexical scores and fitted coefficients](../../results/general_benchmarks_evidence_loss/native-sufficiency-lexical.json) · [Held-out neural results](NATIVE_SUFFICIENCY_TRAINING.md#matched-hpg-results)
