# Class allocation transfers after cold-start training

The decoder trained from random weights with the frozen class allocator improves on separately trained longer counts in **39 published RFCs** and **64 version-one astrophysics papers**. The result clears each registered control in all three seeds. It concerns a decoder trained with previously fitted retrieval coefficients. The cue weights themselves were transferred. [Cold-start development decision](COLD_CLASS_ALLOCATION.md)

![Two independent transfer panels and the magnitude of local logit gradients measured on archived development](../demo/cold-class-transfer.png)

## Independent source evaluation

| Source | Ordinary targets | Longer-count perplexity | Class-only perplexity | Over trained counts | Over own count replay | Over own rotated replay |
|---|---:|---:|---:|---:|---:|---:|
| Published RFCs | 55,911 | 24.3860 | 24.2906 | +3.917 [1.887, 5.929] | +5.301 [4.506, 6.105] | +7.415 [6.327, 8.516] |
| Astrophysics papers | 93,720 | 32.9195 | 32.7872 | +4.026 [2.785, 5.245] | +4.630 [4.286, 4.980] | +6.854 [6.306, 7.389] |

Gains are millinats per target. The paired intervals resample documents across three fixed seeds. The author-connected checks use 23 RFC and 60 astrophysics components and preserve the sign of all primary intervals. The full transferred cue arm yields lower average perplexity, 23.9958 and 32.4598 respectively, and a negative estimate versus counts in one astrophysics seed. It remains a sensitivity comparator after missing the cold development gate. [Aggregate source scores](COLD_CLASS_TRANSFER_RESULTS.json)

Each paired window uses contiguous older evidence and identical local and target token IDs. The CPU seal tests overlap against 21 archived training, development or opened evaluation tapes. The RFC and arXiv rosters were fixed before ranking cold checkpoints. The two panels qualified before opening any predictions. HiPerGator jobs 55232375 and 55232376 complete. Raw texts and per-document prediction receipts remain private. [RFC Editor index](https://www.rfc-editor.org/rfc-index.xml) · [arXiv astrophysics listings](https://arxiv.org/list/astro-ph/2026-11)

## How much gradient reaches the decoder?

Write the emitted probability of the observed token as $q=\alpha p+m$, with local decoder probability $p$, effective local mixture share $\alpha$, and pure memory mass $m$. In the tested reader the score features are detached. Differentiating the ordinary likelihood with respect to the native logits multiplies their standalone gradient by $\alpha p/q$. An autograd fixture checks that factor. Lean verifies that it lies between zero and one and decreases as pure memory mass rises while the native contribution is fixed. [Lean responsibility bounds](DecoderCredit.lean)

On the archived development tape, the class-only arm retains **8.2%** of the standalone decoder's logit-gradient magnitude at random initialization on targets with memory support, and **48.9%** at update 8,192. For other targets it retains **62.6%** and **95.4%**. These are ratios of sums of absolute per-target logit gradients, before aggregation by decoder parameter or optimizer clipping. The local-only model is stronger when memory is bypassed. The gradient diagnostic motivates an intervention on training credit, with the causal effect on learned decoder quality still unresolved. [Gradient aggregates](COLD_DECODER_CREDIT_RESULTS.json)
