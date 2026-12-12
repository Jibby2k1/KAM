# Prefix adaptation and equal-budget mixed pretraining

[BillSum whitespace diagnostic](../layout/README.md)

**The capitalization correction transferred to three of four fresh panels for both PubMed-trained models.** With mixed training and no correction, radial attention beat dot on XSum, arXiv and C4. On legislative text it lost ground. These are distinct effects. The large capitalization improvement also works with ordinary dot attention.

![Direct next-token predictions in four collections](online.png)

[Explore the model and corpus comparisons](https://www.raulv.dev/KAM/results.html#training-mix)

## Did the one-bit safeguard transfer?

Perplexity before → after the online correction. Lower is better. The last column is the percentage of target tokens containing an ASCII capital.

| Panel | PubMed dot | PubMed radial | News dot | News radial | Capitals |
|---|---:|---:|---:|---:|---:|
| XSum | 2,608.23 → 883.02 | 2,618.01 → 882.51 | 160.25 → 160.97 | 158.66 → 159.37 | 10.01% |
| BillSum | 59,000.69 → 426.76 | 62,977.86 → 445.54 | 255.15 → 253.34 | 248.90 → 246.53 | 41.51% |
| arXiv | 185.38 → 186.13 | 182.39 → 183.12 | 548.32 → 510.23 | 544.90 → 506.52 | 0% |
| C4 | 3,168.80 → 937.77 | 3,171.26 → 935.32 | 242.64 → 243.15 | 239.95 → 240.48 | 11.06% |

The PubMed training stream contained no capital-bearing targets. On BillSum, the radial model originally spent 5.582 nats per token deciding which capitalization group to predict. The online mixture reduced this to 0.631. Loss within groups remained 5.469 nats. The corrected model still trailed both news and mixed training on this panel.

The correction rule required at least 0.01 nats saved per token on both architectures, positive means in both orders, at least eight of nine starts positive and both adjusted lower bounds positive. Cells show mean savings in nats, lower bounds over documents and starts, and positive starts.

| Panel | PubMed dot | PubMed radial | Joint decision |
|---|---|---|---|
| XSum | 1.083 (1.059, 1.074) · 9/9 | 1.087 (1.063, 1.077) · 9/9 | Pass |
| BillSum | 4.929 (4.770, 4.834) · 9/9 | 4.951 (4.792, 4.844) · 9/9 | Pass |
| arXiv | −0.004 (−0.004, −0.004) · 0/9 | −0.004 (−0.004, −0.004) · 0/9 | Failed to improve |
| C4 | 1.218 (1.158, 1.208) · 9/9 | 1.221 (1.162, 1.211) · 9/9 | Pass |

All 1,103,904 document-model comparisons satisfied the one-bit bound. These reuse 7,666 documents. The guarantee limits cumulative extra loss relative to the better of two predefined predictors on one document. It permits small losses like those on arXiv. Online scores matched the independent sequence formula within 10⁻¹² nats per document. The largest absolute log-normalization error was below 4 × 10⁻¹⁵.

## What improved before any output correction?

Perplexity for mixed training. The next two columns show the prefix mixture on those same models. The final column evaluates the original radial architecture against original dot in millinats per target, with lower bounds over documents and starts.

| Panel | Dot | Radial | Dot corrected | Radial corrected | Dot − radial, original |
|---|---:|---:|---:|---:|---|
| XSum | 202.95 | 200.35 | 203.69 | 201.12 | +12.93 (12.19, 4.83) · 8/9 |
| BillSum | 231.77 | 242.58 | 219.08 | 228.14 | −45.57 (−48.70, −72.25) · 1/9 |
| arXiv | 195.06 | 193.04 | 195.78 | 193.75 | +10.42 (9.74, 7.59) · 9/9 |
| C4 | 290.57 | 288.09 | 290.07 | 287.67 | +8.60 (7.53, 1.61) · 8/9 |

The three positive comparisons passed. Radial lowered perplexity by 1.28%, 1.04% and 0.86% respectively. On BillSum it raised perplexity by 4.66%. The direction was the same in both complementary mixed training halves, with losses of 16.59 and 74.54 millinats per token. The experiment tested radial superiority, so the reverse finding is descriptive.

The average BillSum disadvantage included 13.42 millinats from predicting the capitalization group and 32.14 from predicting the token within its group. The latter cannot be repaired by changing only group probabilities. This decomposition is descriptive and does not establish which features the model learned.

### Did mixing beat both single sources?

Only dot on BillSum passed against both. News training remained strongest on XSum and C4. PubMed training remained strongest on arXiv. Mixed training avoided the largest single-source failures while sacrificing some performance where one source was particularly useful.

Values are uncorrected single-source loss minus mixed loss in **nats per target**, followed by conditional lower limits over documents and starts and positive starts. Bold indicates a directional pass.

| Panel | Dot vs news | Dot vs PubMed | Radial vs news | Radial vs PubMed |
|---|---|---|---|---|
| XSum | −0.236 (−0.244, −0.248) · 0/9 | **2.553 (2.510, 2.530) · 9/9** | −0.233 (−0.241, −0.244) · 0/9 | **2.570 (2.526, 2.551) · 9/9** |
| BillSum | **0.096 (0.069, 0.055) · 9/9** | **5.540 (5.349, 5.403) · 9/9** | 0.026 (−0.001, −0.024) · 6/9 | **5.559 (5.369, 5.414) · 9/9** |
| arXiv | **1.034 (1.011, 1.011) · 9/9** | −0.051 (−0.057, −0.070) · 0/9 | **1.038 (1.015, 1.021) · 9/9** | −0.057 (−0.062, −0.077) · 0/9 |
| C4 | −0.180 (−0.193, −0.187) · 0/9 | **2.389 (2.315, 2.371) · 9/9** | −0.183 (−0.195, −0.189) · 0/9 | **2.399 (2.324, 2.394) · 9/9** |

The training comparisons used the same directional requirements with minima of 0.01 nats for mixing and 0.001 for architecture. Each bound used 20,000 paired bootstrap draws over either document groups or starts, conditional on the other axis, with orders averaged inside starts. Lower tails were .05/16 for the correction and .05/40 for the training comparisons. No conclusion extends to all text domains or larger models.

## What was tested

We fixed the [two-predictor rule and its one-bit guarantee](../case/README.md) after the earlier exploratory results. One predictor uses the original group probabilities for tokens with and without an ASCII capital. The other uses (c + ½)/(j + 1), where c of j visible tokens contained a capital. Both use the same neural probabilities within each group. Start with equal weights and update them after observing each token, resetting per document. We scored the normalized next-token distribution at every position. No counts from a different training source entered the correction.

Two panels use different collections from the original comparison. Two replicate on separate shards. Each window contributes 150 targets from the first 151 tokens. These are custom next-token evaluations, independent of the summarization tasks distributed with some corpora.

| Collection | Eligible documents | Target tokens | Target bytes |
|---|---:|---:|---:|
| [XSum test](https://huggingface.co/datasets/EdinburghNLP/xsum/tree/7d4d486c2f8ef850b1a11aead99b894ff3dd7da9/data) | 2,048 | 307,200 | 874,626 |
| [BillSum train](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f/data) | 1,522 | 228,300 | 403,957 |
| [arXiv train shard 13](https://huggingface.co/datasets/ccdv/arxiv-summarization/tree/240aaf1a969b3f8cd0ade6986bfad0cd730ee288/document) | 2,048 | 307,200 | 936,078 |
| [C4 English validation shard 7](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en) | 2,048 | 307,200 | 898,903 |

BillSum exhausted all 18,949 rows before the requested 2,048 eligible documents. We recorded the lower denominator before evaluation and kept all qualifying openings. This can select unusual bills. We required distinct XSum IDs and at most one C4 page per normalized hostname, excluding previous panel hosts. We screened document hashes and rejected shared 32-token runs across accepted windows, training prefixes and earlier panels. We verified full-document tokenization. Shorter overlap, related bills and near duplicates remain possible. The tokenizer is unchanged.

### Equal-exposure training

All fits used the [same 1.71M parameter setup](../domain/README.md), 1,024 updates of 32 windows, nine paired initializations and two shared orders. Each mixed fit saw 16,384 news and 16,384 PubMed prefixes. We used two complementary halves, each trained separately, and averaged losses within a start and order. This doubles the total training work for estimating the mixed condition. Each individual model still saw exactly 4,915,200 targets. We did not ensemble predictions. Perplexity is the exponential of pooled mean loss. A difference between mixed and single-source fits includes changes to topic, style and vocabulary coverage.

All 432 original checkpoint hashes and 72 training traces matched. The 36 HPG tasks used 2,251 allocated L4 seconds across 144 fits including the repeats. Independent resampling from the per-document records reproduced all 28 means and 56 bounds.

[Correction protocol](PLAN.md) · [Intake amendment](INTAKE.md) · [Training protocol](POOL.md) · [Predictor](online.py) · [Training](scale.py) · [Aggregate arrays](aggregates.npz) · [Analysis](analyze.py) · [Plot](chart.py)

Run `python check.py` with PyTorch, `python analyze.py` with NumPy and `python chart.py` with Matplotlib. The _loss arrays average over documents and index training stream (news, PubMed, first mixed half, second mixed half), start, order, architecture (dot, radial) and measurement (original loss, mixture loss, prefix-only group replacement loss, within-group loss). The _doc and _fit arrays store the seven contrasts averaged over fits or documents respectively. Training requires the original tensors, vocabulary mask and CUDA. No article text or identifiers are distributed.
