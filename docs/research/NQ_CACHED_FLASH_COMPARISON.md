# Verified sparse and full Flash serving on Natural Questions

The long QASPER run established an exact-output speedup against repeated uncached execution of the same 32-query reader. This comparison gives full Flash the same static KV cache and the same verifier. It tests which speed gains come from caching and which persist when the attention policies have an equal serving implementation. [Long QASPER exact cache results](RESPONSE_WINDOW_CACHE_FIDELITY.md#exact-4k8k-generation-on-64-qasper-papers)

Freeze 48 supported/native-unanswerable pairs from the 96-pair Natural Questions test. Sample 16 pairs in each of the three context bands, with balanced length signs within bands and no score-dependent selection. Pair all six readers at the same 24-token cap, batch size four, three frozen adapter checkpoints, and HPG RTX PRO 6000 hardware. Use the same prompt tokens, grader, cache buffer, adapter and vocabulary projection. Full Flash and tail 32 each have their own ordinary uncached reference for exact output tokens and lengths. The conventional KV path returns its proposal without verification. The verified path checks its proposal and can make one cached retry with a final exact fallback. First-decision timing gives the internal logits. Completion timing includes every verification and retry.

A verified hybrid advantage requires exactness for both verified readers, at least 5% paired median time savings versus verified full Flash with a positive lower confidence bound, and a supported F1 lower confidence bound no worse than −2 points. Also compare with ordinary cached full Flash to expose the cost of imposing the exactness requirement. [Frozen 48-pair manifest](../../results/general_benchmarks_evidence_loss/nq-cached-readers-manifest.json) · [Matched runner](../../scripts/eval_kam_nq_cached_readers.py)

## HiPerGator results

![Batch completion p50 and p95 and exact output counts for QASPER verification and the matched Natural Questions serving comparison](../../results/general_benchmarks_evidence_loss/verified-cache-serving.png)

Both verified readers matched **288/288** visible token sequences and lengths against their own uncached references. Both ordinary caches matched **286/288** and all first-decision logits. In each reader two of 72 batches needed a retry and both second proposals passed verification. The small token differences in the ordinary caches did not change the aggregate graded scores. [Matched summary and paired intervals](../../results/general_benchmarks_evidence_loss/nq-cached-readers-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/nq-cached-readers-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/nq-cached-readers-hpg-accounting.txt)

| Reader | Serving method | Exact outputs | Supported F1 | Supported EM | Native abstention | First logits p50 | Completion p50 / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tail 32 | Uncached | 288/288 | 67.48 | 59.03% | 65.97% | 0.664 s | 4.840 / 28.171 s |
| Tail 32 | Conventional static KV | 286/288 | 67.48 | 59.03% | 65.97% | 0.663 s | **0.751 / 1.716 s** |
| Tail 32 | Verified static KV with retry | 288/288 | 67.48 | 59.03% | 65.97% | 0.665 s | 1.476 / 3.309 s |
| Full Flash | Uncached | 288/288 | 68.20 | 60.42% | 63.89% | 0.679 s | 5.111 / 31.443 s |
| Full Flash | Conventional static KV | 286/288 | 68.20 | 60.42% | 63.89% | 0.683 s | 0.781 / 1.894 s |
| Full Flash | Verified static KV with retry | 288/288 | 68.20 | 60.42% | 63.89% | 0.684 s | 1.471 / 3.659 s |

With verification held fixed, the hybrid reader had **2.82% [1.24%, 4.75%]** paired median time savings and **−0.71 F1 points [−6.71, 4.35]** versus full Flash. The verified hybrid was **80.86% slower [75.87%, 83.90%]** by the paired median than conventional cached full Flash. Neither the five-percent verified speed criterion nor the F1 noninferiority bound passed. Both verified readers used about **3.11 GiB** above the loaded model at the median and **7.18 GiB** at p95. The whole-generation gains relative to repeated uncached execution show the value of cache reuse. Verification restored exactness for both attention policies and still required an additional full forward.
