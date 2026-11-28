# Can matched continued training recover sparse attention quality?

The resumed HPG evaluation recovered the full three-seed panel. Training under protected attention gave a small, consistent perplexity advantage over training under Flash when both used protected attention at inference. It yielded no consistent gain in mirrored retrieval. The best 8K protected-runtime perplexity was 11.87, versus 10.44 with Flash at both training and inference.

Three frozen Llama checkpoints gave lower perplexity and better 4K retrieval under Flash than under all-layer protected shortlisting. Continue the same four live-token adapters under each runtime with the Llama backbone fixed. Cross the training runtime with the evaluation runtime to distinguish sparse-specific recovery from ordinary domain adaptation.

## Fixed pilot and experiment

- Verify that the differentiable sparse training path uses the original Triton routes. Check BF16 outputs against the deployed kernel and gradients against independent masked Torch attention. Treat the discrete selection as fixed during backpropagation. [PyTorch FlexAttention implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/attention/flex_attention.py)
- Select 96 books by hashed ID from the official PG-19 training split. Record object hashes, book IDs and token windows. Each seed uses a fixed 128-window, 4,096-token exposure schedule, matched across arms. Test on the frozen PG-19 and natural retrieval panels only after training. [PG-19 split](https://github.com/google-deepmind/pg19)
- Start each pair from the same parameter and optimizer initialization. Use 128 AdamW steps, peak learning rate \(8\times10^{-5}\), cross-entropy on the final 256 targets per window, and a 0.5 forward-KL penalty toward the matched starting Flash model at sixteen selected targets. Cache the teacher states once per seed. Run three training updates in each arm as a memory, gradient and compiler gate before spending the full training budget.
- Evaluate the fixed last checkpoint, without selection on the test panels, under both Flash and protected shortlisting. Report perplexity and mirrored retrieval at 4K and 8K, including the train-by-evaluation interaction. Keep the same A/B scoring, frozen fixtures and source overlaps as in the prior evaluations.

## Training fidelity and cost

The training sample yielded 277 eligible windows from 96 official training books. Every paired seed consumed the same 128 windows and 524,288 input tokens. The teacher cache held sixteen 4,096-dimensional BF16 hidden states per step, with matching exposure and initial adapter hashes.

On the GPU reference test, the largest absolute forward difference between the serving and differentiable sparse kernels was 0.00390625 at 1K and 4K. Relative gradient errors at 1K versus the independent fixed-mask Torch computation were 0.274% for queries, 0.266% for keys, and 0.252% for values. The same 32-by-64 routing mask was applied in 128-token FlexAttention scheduling tiles. A smaller internal tile and one pipeline stage fit the RTX PRO 6000 compiler's shared-memory limits.

Across three seeds, the measured training loop used 9,068–9,079 input tokens per second for Flash and 7,387–7,615 for the differentiable protected route. Peak allocated memory was about 31.24 GiB in both cases. These measurements cover the 128-update adapter continuation and use an explicit differentiable adapter path. Evaluation uses the frozen serving kernels.

[Paired training receipts and archived checks](../../results/general_benchmarks_sparse_adaptation_training/summary.json) · [Scheduler records](../../results/general_benchmarks_sparse_adaptation_training/scheduler.tsv)

## Frozen-holdout results

Every row uses the same three starting checkpoints. At each width, the language panel scores 1,024 next-token targets per book on 23 PG-19 books. Each retrieval panel has 128 questions, and mirrored accuracy measures whether swapping A and B moves the logit margin toward the correct endpoint. The width and evidence are fixed within each comparison.

| Context | Continued training | Inference | PG-19 perplexity ↓ | MuSiQue mirrored ↑ | HotpotQA mirrored ↑ |
| --- | --- | --- | ---: | ---: | ---: |
| 4K | None | Flash | 11.02 | 74.48% | 62.24% |
| 4K | None | Protected | 12.25 | 59.64% | 43.49% |
| 4K | Flash | Flash | 10.67 | 75.26% | 62.50% |
| 4K | Protected | Flash | 10.70 | 75.52% | 62.50% |
| 4K | Flash | Protected | 11.86 | 59.90% | 46.35% |
| 4K | Protected | Protected | 11.80 | 58.07% | 44.01% |
| 8K | None | Flash | 10.81 | 55.47% | 42.71% |
| 8K | None | Protected | 12.35 | 50.78% | 49.22% |
| 8K | Flash | Flash | 10.44 | 55.21% | 44.53% |
| 8K | Protected | Flash | 10.46 | 57.03% | 43.23% |
| 8K | Flash | Protected | 11.92 | 48.18% | 49.22% |
| 8K | Protected | Protected | 11.87 | 45.83% | 48.70% |

With protected inference held fixed, switching training from Flash to protected attention reduced next-token loss by 0.00462 nats at 4K and 0.00475 at 8K, about 0.5% in perplexity at either width. The train-by-inference interaction in next-token loss was −0.00717 nats [−0.00935, −0.00500] at 4K and −0.00698 [−0.00925, −0.00482] at 8K. The interaction subtracts the effect of switching training under Flash inference from the effect under protected inference. Both training arms lowered PG-19 perplexity under both inference modes.

| Context | MuSiQue mirrored interaction, points [95% interval] | HotpotQA mirrored interaction, points [95% interval] |
| --- | ---: | ---: |
| 4K | −2.08 [−7.09, +2.89] | −2.34 [−7.03, +2.34] |
| 8K | −4.17 [−10.68, +2.34] | +0.78 [−4.69, +6.51] |

Intervals resample books or question families and condition on the three seed checkpoints. At fixed protected inference, the point estimates from switching training to protected were lower on both retrieval panels at both lengths. The 128-step continuation optimized next-token loss and teacher KL. It recovered a small portion of the protected inference language-modeling gap while leaving evidence retrieval unresolved. Protected training also used 16.7% fewer input tokens per second than Flash at the median of the three seeds.

[Verified evaluation summary and strata](../../results/general_benchmarks_sparse_adaptation_training/evaluation-summary.json) · [Raw evaluation receipts](../../results/general_benchmarks_sparse_adaptation_training/evaluation-outcomes.json.gz) · [Resumed HPG tasks](../../results/general_benchmarks_resumed_hpg_nov28/tasks.tsv) · [Replay script](../../scripts/summarize_kam_sparse_adaptation.py)
