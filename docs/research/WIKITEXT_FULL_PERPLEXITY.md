# Full WikiText-103 test perplexity at 4K and 8K

The previous WikiText-103 score used 32,768 sampled tokens. Evaluate the complete publisher raw test stream with the same registered Llama tokenizer and fixed 4,096- and 8,192-token context caps. Join all publisher lines with two newlines. Omit the first token, which has no predecessor. Score every later token exactly once in chronological blocks of up to 1,024 targets. For each block, overlap its usable preceding context without counting the overlap again. Compute exact token accounting and float32 cross-entropy of the model's vocabulary logits. Report mean NLL and its exponential, with 62 original article clusters in paired intervals. [Pinned publisher split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) · [Strided evaluation](https://huggingface.co/docs/transformers/perplexity) · [Exact target accounting](PerplexityWindows.lean)

Compare untouched Flash and untouched protected attention. On full Flash, evaluate the previously frozen, parameter-matched KAM and dot residual adapters trained at the common development-selected KL weight 0.5. Separately compare the three matched top-four linear and soft linear live-token checkpoints. Add a protected-backbone read of each top-four checkpoint to separate the adapter's live selection from changing the underlying Llama reader. Freeze file identities and recorded training exposure before scoring. The models and hyperparameters are already fixed, and the expanded test contains the earlier sampled Wikipedia slice. Base model pretraining exposure remains unmeasured.

The main comparison is top-four linear versus soft linear at 8K. Mark noninferiority if the upper 95% paired article-bootstrap bound on relative perplexity is at most +1%. A perplexity superiority claim additionally needs a point reduction of at least 1%, an upper bound below zero, and a reduction in two or more matched seeds. Report run timings and peak allocations by arm as standalone diagnostics. The primary quality comparison holds target coverage, training exposure, tokenizer, and context cap fixed. Do not use noninterleaved run times to claim a serving speedup.


The pilot's optimized sparse-attention kernel differed from the original explicit live-token read by as much as 0.0357 NLL on one synthetic target and missed its 0.03 tolerance. Before any benchmark scores, fix the quality run to use the same original explicit FP32 adapter reductions for both live-token arms. The updated synthetic pilot requires agreement between cross-entropy and an independently computed log-sum-exp-minus-target score to 0.00002 NLL. Its optimized-kernel comparison remains a separate diagnostic. Standalone live-token timings therefore describe the reference evaluation implementations.


## Full publisher test results

All seventeen HiPerGator runs scored exactly **289,075** targets at each context cap, in the same strided windows. The target accounting covers all 4,358 publisher rows and 62 article groups. The explicit GPU pilot matched the independent loss formula to **0.00000191** NLL on all 512 synthetic targets. [Numeric results](../../results/general_benchmarks_evidence_loss/wikitext103-full-summary.json) · [Verifiable run receipts](../../results/general_benchmarks_evidence_loss/wikitext103-full-outcomes.json.gz) · [Scheduler record](../../results/general_benchmarks_evidence_loss/wikitext103-full-scheduling.txt)

| Model and prefill policy | 4K perplexity ↓ | 8K perplexity ↓ |
|---|---:|---:|
| Untouched Llama, Flash | 7.227 | 7.201 |
| Untouched Llama, protected | 8.073 | 8.099 |
| Fixed-memory residual KAM, Flash | 6.622 | 6.569 |
| Parameter-matched dot residual, Flash | 6.529 | 6.491 |
| Live soft linear, Flash | 6.529 | 6.492 |
| Live top-four linear, Flash | **6.517** | **6.478** |
| Same live top-four, protected | 7.087 | 7.124 |

At 8K, fixed-memory KAM's perplexity was **1.19% higher [1.07, 1.31]** than dot. At the same context length, live top-four selection lowered perplexity against its own soft-linear control by **0.22% [0.14, 0.30]** and lowered it in all three seeds. It passed the noninferiority threshold and missed the preregistered 1% minimum for superiority. Changing only that top-four checkpoint's backbone from Flash to protected raised perplexity **9.97% [8.68, 11.31]**. With the same tokenizer and all continuations held fixed, the perplexity penalty from replacing the backbone is much larger than the small live adapter difference.

![Relative perplexity effect by intervention and context length](../demo/media/wikitext-attention-ppl.png)

Comparing 4K with 8K over identical target tokens, untouched Flash improved by **0.36%**. The top-four adapter with Flash improved **0.60%**, while the same adapter with protected attention deteriorated **0.52%**. These are two fixed context lengths on one publisher corpus. The result motivates crossing the frozen training selector with the actual run-time selector to isolate concentration during fitting from concentration at evaluation.
