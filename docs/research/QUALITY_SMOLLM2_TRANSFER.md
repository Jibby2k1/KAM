# Does the final dense query window transfer to SmolLM2?

Full dense reached **50.00%** order-balanced accuracy on the fresh test. Final-256 reached **52.08%**, final-1024 reached **50.00%** and protected shortlisting reached **45.83%**.

## Fresh intact articles and a capability check

Use the publisher's QuALITY v1.0.1 HTML-stripped train articles, disjoint from all 115 articles in the earlier development release by article identifier and normalized text. Select eight calibration articles and 24 held-out articles, with one publisher-hard and one other question per article. The fixed hash selection balances the 2,048–4,096 and 4,097–8,192-token ranges. Native articles stay intact and in their original order. The 48 held-out questions use unpadded prompts of 2,724 to 8,069 tokens. This checks transfer to fresh articles in this project. The public source split may have appeared in model pretraining. [Publisher release](https://github.com/nyu-mll/quality/tree/main/data/v1.0.1)

Pin the untouched BF16 SmolLM2-1.7B-Instruct checkpoint and run it on an Apple M5 with MLX. Before opening the held-out results, require full-context dense accuracy of at least 35% and at least eight points above the article-removed control on the sixteen separate development questions. Full dense achieved 50.0% after balancing option positions, compared with 37.5% for question only. The capability check passed. [Pinned checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674)

## Compare the same token choices and real prefill

Each question is scored in four cyclic answer orders. Each forward pass reads the entire prompt and produces the four answer logits, without using cached past states. Balance scores by aligning the four logits to their underlying answer texts before averaging. The comparison uses full native causal SDPA, protected eight-block shortlisting, and a final dense query window of 256 or 1,024 tokens. The final window begins at the last tile boundary at or before the nominal start. Earlier queries use the same shortlist. Every policy uses the same model, tokenizer and output projection.

The shortlist protects the current, previous and first 64-token blocks. It ranks the remaining blocks using four key means per block at the first query in each 32-token tile. Kept keys use exact token scores in causal SDPA after gathering K and V. CPU reference checks validate partial widths, grouped query heads and the causal final window. The GPU arithmetic is checked against both the same-route CPU reference and the precision of the native fused baseline.

The primary comparison uses article-resampled paired intervals on position-balanced accuracy and four-choice NLL. The candidate gate requires the final-256 accuracy lower bound to reach −2 points versus full dense, the point NLL increase to stay at or below 0.02 and a measured prefill speed benefit. The test is scoped to one fixed checkpoint and 24 articles.

| Attention | Original order | Order-balanced | All four correct | Four-choice NLL |
| --- | ---: | ---: | ---: | ---: |
| Fused dense | 33.33% | 50.00% | 2.08% | 1.1659 |
| Protected shortlist | 33.33% | 45.83% | 0.00% | 1.1993 |
| Final 256 dense | 39.58% | 52.08% | 0.00% | 1.1889 |
| Final 1024 dense | 35.42% | 50.00% | 0.00% | 1.1782 |

Final-256 changed balanced accuracy by +2.08 [−8.33, +12.50] points and NLL by +0.0230 [−0.0009, +0.0480] versus full dense. Its balanced difference versus protected shortlisting was +6.25 [−10.42, +20.83] points. Final-1024 changed balanced accuracy by +0.00 [−10.42, +10.42] points versus full dense. Dense answered one question correctly in every option position. The other policies had zero all-four successes. The balanced scores rely on averaging all four views.

## Separate synchronized timing

Profile a fixed 2,048-, 4,096- and 8,192-token input with two warmups and nine interleaved batch-one trials per policy. The fixture concatenates development prompt tokens to cover all widths. Times include the resident model's full forward, shortlist construction, K/V gather and the four-option projection. Report wall median and p95 and maximum incremental active MLX allocation above the resident weights and input.

| Tokens | Attention | Wall p50 | Wall p95 | Maximum incremental peak |
| ---: | --- | ---: | ---: | ---: |
| 2,048 | Fused dense | 1590.37 ms | 1659.60 ms | 536.00 MiB |
| 2,048 | Protected shortlist | 2601.55 ms | 2648.00 ms | 732.44 MiB |
| 2,048 | Final 256 dense | 2452.56 ms | 2606.70 ms | 684.61 MiB |
| 2,048 | Final 1024 dense | 1944.59 ms | 2030.04 ms | 613.17 MiB |
| 4,096 | Fused dense | 3428.16 ms | 3544.77 ms | 576.00 MiB |
| 4,096 | Protected shortlist | 5532.74 ms | 6056.04 ms | 851.01 MiB |
| 4,096 | Final 256 dense | 5362.98 ms | 5905.36 ms | 783.02 MiB |
| 4,096 | Final 1024 dense | 5023.11 ms | 5174.67 ms | 739.94 MiB |
| 8,192 | Fused dense | 5132.28 ms | 6769.32 ms | 896.00 MiB |
| 8,192 | Protected shortlist | 8436.87 ms | 10960.70 ms | 1350.26 MiB |
| 8,192 | Final 256 dense | 8807.65 ms | 11610.16 ms | 1315.29 MiB |
| 8,192 | Final 1024 dense | 7692.56 ms | 10389.60 ms | 1208.54 MiB |

The final-256 candidate missed the joint accuracy, loss and speed gate. At 8K it took 71.61% longer than dense and used 419.29 MiB more incremental peak allocation. The timing result measures the Apple MLX gather implementation, which materializes shortlisted keys and values before attention. The previous HPG experiment used Triton indexed reads and its own fused dense baseline. [HPG native QuALITY comparison](NATIVE_LONG_DOCUMENT_QA.md) · [Gather reuse analysis](SHORTLIST_ROUTE_REUSE.md)

![Paired native-document accuracy and synchronized Apple GPU prefill](../../results/general_benchmarks_quality_smollm2/native-transfer.png)

## Reproduce the comparison

Use MLX 0.32.5, MLX LM 0.32.2 and Transformers 5.14.0. The preparation script verifies the earlier article manifest and rebuilds the four orders from the pinned publisher ZIP. Score the development panel, write its gate receipt with the summary script, and use that receipt to unlock test scoring. Run the separate prefill phase on the same device. The repo preserves prompt digests, labels, logits and timings.

[Dev manifest](../../results/general_benchmarks_quality_smollm2/dev-manifest.json) · [Capability gate](../../results/general_benchmarks_quality_smollm2/gate.json) · [Test manifest](../../results/general_benchmarks_quality_smollm2/test-manifest.json) · [Per-question results](../../results/general_benchmarks_quality_smollm2/test.json) · [Paired summary](../../results/general_benchmarks_quality_smollm2/summary.json) · [Timing traces](../../results/general_benchmarks_quality_smollm2/profile.json)

[Panel preparation](../../scripts/prepare_kam_quality_backbone_transfer.py) · [GPU reader](../../scripts/eval_kam_quality_backbone_transfer.py) · [Quality analysis](../../scripts/summarize_kam_quality_backbone_transfer.py)
