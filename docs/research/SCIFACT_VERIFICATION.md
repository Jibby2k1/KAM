# Scientific claim verification on the labeled SciFact development set

Freeze all 300 author-labeled development claims against the complete 5,183-abstract original corpus. The data labels 124 supported, 64 contradicted and 112 with no annotated evidence. The original benchmark withholds test stance labels. The archive and all member files are pinned, and no claim from the separate training split enters this evaluation. Measure corpus retrieval with BM25, frozen exact E5 cosine and fixed reciprocal-rank fusion at constant 60. Report abstract recall at 1, 4, 8 and 10 and nDCG@10 on claims with annotations. Include query encoding and full-corpus ranking in serial CPU/GPU measurements. Keep the offline index build separate. [Primary data and grants](https://github.com/allenai/scifact) · [Original paper](https://aclanthology.org/2020.emnlp-main.609/) · [Author metric](https://github.com/allenai/scifact/blob/master/doc/evaluation.md)

Score the union of the first four abstracts from each retriever and a separate author-judged comparison. Hold all claims, full abstract texts, document identities, prompt templates and tokenization fixed across the three-seed parameter-matched residual KAM and dot adapters and untouched Llama. Both matched adapters use the existing development-selected KL weight 0.5. Select between supports, contradicts, and insufficient evidence from A/B/C logits. Rotate their positions over three balanced presentations and average continuous logits before choosing a stance. Fixed additive slot bias cancels under this cycle, with context-dependent order effects still measurable. Report the first placement separately. [Development checkpoint selection](MATH_KL_TRANSFER.md) · [Balanced score proof](ChoiceRotation.lean)

Choose the abstract with the largest positive support-or-contradiction margin against insufficient evidence. A claim with no positive margin receives an insufficient-evidence decision. Report three-way macro F1, annotated insufficient-evidence accuracy, and joint correct stance with an annotated retrieved abstract on the 188 evidence claims. Also report abstract-plus-stance F1 across detected abstracts. That score omits the original evaluator's sentence-rationale requirement. Unknown membership in the curated evidence labels is distinct from actual scientific truth.

The primary comparison uses fixed fused top four and the pooled readout. Require **3 points** of paired KAM improvement over dot on joint evidence-and-stance accuracy with a positive claim-bootstrap lower 95% bound. Keep insufficient-evidence accuracy within **2 points** of dot. Lock documentation and retrieved pools before testing adapters. Report per-seed effects and evidence retrieval ceilings before attributing a failure to the reader.


## Full corpus and frozen reader results

| Retriever | Recall@1 | Recall@4 | Recall@10 | nDCG@10 | Serial retrieval p50 |
|---|---:|---:|---:|---:|---:|
| BM25 | 69.10% | 84.35% | 92.95% | 81.63% | 0.34 ms |
| Frozen E5 | 72.56% | 90.15% | **95.78%** | 85.32% | 2.40 ms |
| Reciprocal-rank fusion | **76.29%** | **90.75%** | 95.32% | **86.76%** | 3.03 ms |

Retrieval scores use the 188 evidence-bearing development claims. The average annotated abstract recall can credit a subset of a claim's valid documents. The serial timings include query encoding and ordering over all 5,183 abstracts. Corpus preparation took 0.55 seconds for BM25 and 4.59 seconds for the cached dense encodings on this run. The reader scored the same 2,288 claim-document pairs across weights. [All recall cuts and reader outcomes](../../results/general_benchmarks_evidence_loss/scifact-stance-summary.json) · [Manifest and numerical scores](../../results/general_benchmarks_evidence_loss/scifact-stance-outcomes.json.gz)

| Reader with fixed fused pool | Joint on evidence claims | Three-way macro F1 | Correct insufficient evidence | Abstract and stance F1 |
|---|---:|---:|---:|---:|
| KAM | 51.42% | 49.62 | 55.36% | 40.78 |
| Dot | 51.06% | 49.81 | 56.55% | 40.69 |
| Untouched Llama | 48.40% | 50.15 | 60.71% | 41.76 |

For the primary joint outcome, KAM minus dot was **+0.35 points [−0.89, 1.77]** with seed changes **−0.53, +2.13 and −0.53**. The model superiority gate missed and the insufficient-evidence guard held at **−1.19 points**. Pooling the three orders raised joint KAM recovery from **43.09% to 51.42%** and dot from **41.84% to 51.06%**. Under the separately judged abstract comparison, joint evidence success was **60.99%** for KAM, **59.93%** for dot and **57.98%** for untouched. Contradiction F1 was about **18.42** for all three fused-pool pooled readers. The results implicate stance reading in addition to abstract retrieval and motivate a rationale-only control with exact source annotations. [Promotion decision and per-seed comparisons](../../results/general_benchmarks_evidence_loss/scifact-stance-summary.json) · [GPU schedule](../../results/general_benchmarks_evidence_loss/scifact-stance-scheduling.txt)

## Original sentence-rationale metrics

A later replay attaches the same blind BM25 top-three sentence selector to every frozen top-four abstract stance. It scores all four original abstract and sentence P/R/F1 variants with the pinned publisher evaluator on the same 300 historical development claims. Sentence-plus-label F1 is **15.10 KAM**, **15.19 dot** and **15.63 untouched Llama**. The paired matched contrast spans zero. The replay reproduces the abstract-only stance F1 above before measuring sentence rationales. [Full evidence metrics and independent replay](../../scripts/replay_inputs/scifact_standard_rationale/README.md)
