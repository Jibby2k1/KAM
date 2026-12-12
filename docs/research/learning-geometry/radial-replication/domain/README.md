# Does fixed radial attention help on text from another source?

[Capitalization diagnostic](../case/README.md)

**The gain transferred in two of four comparisons.** News-trained models predicted C4 better with radial attention. PubMed-trained models predicted arXiv better. On the other two paths, the evidence fell short. A broad transfer claim failed.

![Paired differences by training and evaluation corpus](domain.png)

## Held perplexity

Lower is better. Each row scores the same 307,200 target tokens across all five arms. The first two columns compare fixed scores. The last three give each model the same six learned scale parameters. The arrows point from training to evaluation.

| Source pair | Dot | Radial | Scaled dot | Scaled radial | Scaled cosine |
|---|---:|---:|---:|---:|---:|
| News → arXiv | 550.85 | 547.24 | 551.17 | 547.00 | 549.86 |
| News → C4 | 240.61 | 238.08 | 240.62 | 238.10 | 239.32 |
| PubMed → arXiv | 185.75 | 182.77 | 185.76 | 182.75 | 183.38 |
| PubMed → C4 | 3,144.85 | 3,149.46 | 3,145.36 | 3,150.69 | 3,130.31 |

The fixed radial perplexity reduction was 1.05% on news → C4 and 1.60% on PubMed → arXiv. Both also passed with learned scales against scaled dot. Only news → C4 passed against scaled cosine. Giving dot a learned multiplier did not close the two strongest gaps.

The absolute transfer failures matter. **Every PubMed-trained arm performed worse on C4 than uniform probabilities over the 2,046 tokens**, which yield perplexity 2,046. Changing the training corpus mattered much more than changing the score. The highest mean perplexity alone does not establish a significant disadvantage between architectures.

### Bits per target byte

| Source pair | Dot | Radial | Scaled dot | Scaled radial | Scaled cosine |
|---|---:|---:|---:|---:|---:|
| News → arXiv | 2.9801 | 2.9770 | 2.9804 | 2.9768 | 2.9793 |
| News → C4 | 2.6948 | 2.6896 | 2.6948 | 2.6896 | 2.6921 |
| PubMed → arXiv | 2.4668 | 2.4592 | 2.4669 | 2.4591 | 2.4608 |
| PubMed → C4 | 3.9580 | 3.9587 | 3.9581 | 3.9589 | 3.9557 |

## Paired decisions

Values give mean millinats saved per token by radial, adjusted lower limits over documents and starts, then positive paired starts. The [frozen rule](PLAN.md) required at least one millinat saved, both lower limits positive, eight positive starts and both training order means positive. Bold marks a pass for that specific comparison. No column passed all four.

| Source pair | Fixed dot − radial | Scaled dot − radial | Scaled cosine − radial |
|---|---|---|---|
| News → arXiv | 6.57 (5.85, −5.46) · 7/9 | 7.60 (6.92, −4.16) · 8/9 | 5.22 (4.46, −3.61) · 6/9 |
| News → C4 | **10.57 (9.49, 9.31) · 9/9** | **10.55 (9.47, 8.68) · 9/9** | **5.11 (4.08, 2.24) · 9/9** |
| PubMed → arXiv | **16.16 (15.24, 11.67) · 9/9** | **16.38 (15.41, 11.98) · 9/9** | 3.45 (2.39, −2.44) · 7/9 |
| PubMed → C4 | −1.46 (−2.54, −9.43) · 4/9 | −1.69 (−2.78, −10.48) · 3/9 | −6.49 (−7.96, −14.65) · 2/9 |

News → arXiv illustrates the importance of repeating training. Resampling articles at fixed models gave a positive lower limit in all three comparisons, yet resampling starts at fixed articles did not. More test articles alone would leave that uncertainty unresolved.

## A simple frequency diagnostic

After examining the primary results, we fitted an add-half unigram distribution to each training stream's target counts. It ignores context entirely. Its perplexity on arXiv was 1,194.70 from news and 853.29 from PubMed. On C4 it was 1,110.33 from news and 3,824.15 from PubMed. Even the vocabulary frequencies show a large mismatch in the weakest direction.

For each evaluation article we subtracted the other training stream's unigram loss from the current stream's unigram loss. We split by this difference within each source pair. A high value means the article's tokens were comparatively surprising under the current training frequencies.

| Fixed radial savings in millinats | Lowest quarter | Highest quarter |
|---|---:|---:|
| News → arXiv | 3.71 | 10.05 |
| News → C4 | 5.14 | 12.77 |
| PubMed → arXiv | 15.28 | 15.86 |
| PubMed → C4 | 2.87 | −6.07 |

The frequency difference helps describe the weak PubMed → C4 result. It cannot provide a general rule for choosing radial. For both news-trained comparisons, the highest quarter had larger mean gains. The diagnostic uses the observed target tokens and cannot serve as an inference-time selector. [Recompute the diagnostic](mismatch.py) · [Anonymous unigram losses](frequency.npz)

## Training and panels

We trained separate [two-layer decoders](../scale/README.md) from scratch on CNN/DailyMail news and PubMed. Each fit used 32,768 article prefixes and 4,915,200 target tokens with the original 1,024-update AdamW schedule, width 192 and three heads per layer. We used nine new starts (20401–20409) and two shared permutations (PCG64 93831 and 102779). Only the last checkpoint was scored on the new text. No adaptation or model selection used either evaluation set.

The fixed models have 1,711,806 parameters. Radial subtracts half the squared key length from the dot product before the common division by the square root of head width. Scaled models add one positive multiplier per head per layer, exponentiating a learned log scale initialized at zero without weight decay. Scaled cosine first normalizes queries and keys to unit length and multiplies the cosine by eight, the square root of head width. These three arms each have 1,711,812 parameters. Training exposure is matched. No temperature sweep was conducted.

We used the first 2,048 eligible articles in [arXiv summarization training shard 12](https://huggingface.co/datasets/ccdv/arxiv-summarization/tree/240aaf1a969b3f8cd0ade6986bfad0cd730ee288/document) and 2,048 eligible pages from distinct normalized hostnames in [C4 English validation shard 6](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en). Each document contributes tokens 2–151, or 307,200 targets per panel. The arXiv targets cover 938,623 bytes and C4 covers 901,796. We checked article digests and full tokenization. An independent hash pass confirmed no shared 32-token runs between different evaluation prefixes or with the training prefixes. Shorter overlap and near duplicates remain possible. The shared 2,046-token vocabulary was held fixed. These are custom source-transfer panels. The tokenizer and broader research history need not be independent of the text domains.

Each paired contrast averages both orders within each start. One bootstrap resamples 2,048 articles or hosts with starts fixed. A second resamples nine starts with articles fixed. We used 20,000 draws per axis and .05/24 lower tails over twelve comparisons and two axes. The resulting limits are conditional. Orders reuse the same documents. Perplexity exponentiates pooled mean token loss. Bits per byte use the total log loss divided by the number of target bytes and log 2. This is code length for the fixed segmentation.

[Protocol](PLAN.md) · [Decoder](decoder.py) · [Training](scale.py) · [Checks](fixture.py) · [Aggregate data](domain.npz) · [Statistics](analyze.py) · [Plot](chart.py)

Run `python analyze.py` with NumPy and `python chart.py` with Matplotlib. The x array indexes training source, start, order, arm (dot, radial, scaled dot, scaled radial, scaled cosine), evaluation panel and anonymous prefix. Training requires the screened inputs and CUDA. The release includes no article text, hostnames or identifiers.

All 180 fits passed backbone initialization and parameter checks. Initial fixed and scaled counterparts agreed exactly. The 18 single-L4 tasks used 2,116 allocated GPU seconds including evaluation.
