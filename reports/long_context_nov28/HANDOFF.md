# KAM long-context research handoff

November 28, 2026 · HiPerGator and Apple M5 · Matched long-context experiments

## What the protected shortlist keeps

The protected shortlist kept **14.98%** of the dense attention mass assigned to the earlier annotated MuSiQue passage outside block zero at the decision query. The development-selected 16-layer Flash fallback kept **75.43%**, compared with **57.49%** for the equal-depth periodic fallback. The earlier passage ended a median 3,886 tokens before the gold endpoint ended. These are fractions of the mass on the annotated passage. At the final query that passage region received about 0.157% of total dense key mass on average.

The selected layers were locked on 48 separate development questions. The test used the same 320 MuSiQue questions and 48 PG-19 books at 4,096 tokens for all arms. Each question was run with the two fixed endpoints in both orders. The mirrored score averages away the shared A/B position preference by comparing the two margins.

| Attention policy | PG-19 perplexity ↓ | MuSiQue mirrored retrieval ↑ | 4K prefill p50 ↓ |
| --- | ---: | ---: | ---: |
| Full Flash | 10.2098 | 68.44% | 193.63 ms |
| Periodic Flash in 16 layers | 10.8030 | 59.58% | 189.27 ms |
| Selected Flash in 16 layers | 10.4835 | 59.38% | 189.27 ms |
| Protected shortlist in all layers | 11.2023 | 53.33% | 185.12 ms |

The selected mask improved perplexity at the periodic mask's measured latency. The 4K incremental peak was 469.14 MiB for all four policies. At 8K, the selected fallback took 425.97 ms versus 446.64 ms for Flash, with identical measured incremental peak. Its mirrored-retrieval difference versus periodic was −0.21 percentage points [−4.60, +4.22]. Its gap versus Flash was −9.06 points [−13.41, −4.72]. The per-layer and per-head audit, paired records and absolute GPU timings are published with the main report. [Distant-evidence audit](../../docs/research/DISTANT_EVIDENCE_FALLBACK.md) · [Layer and head records](../../results/general_benchmarks_evidence_fallback/layer-head.csv)

## What the follow-ups establish

| Follow-up | Measured effect | Scope |
| --- | --- | --- |
| Final-256 Flash | +7.40 points over the preceding equal-size window on the original holdout | The difference versus protected shortlisting reversed on a fresh 8K MuSiQue panel. |
| Earlier passage replacement | Signed margin fell by 0.442 logits with Flash, 0.127 with final-256 and 0.016 with protected shortlisting | The same tokens replaced a nearby background span in the matched control. |
| Explicit evidence pins | +10.97 points on unlinked MuSiQue and +10.42 on unlinked HotpotQA at 4K | The prompt supplied the earlier span. The linked and 8K paired intervals include zero. |
| Fixed-budget routing fit | Best small router kept 91.570% of dense mass versus 91.436%, with an exact oracle at 92.190% | 13 disjoint 4K PG-19 development books, frozen dense states. |
| Output-reconstruction layer budget | 59.64% vs. 42.71% for Flash on 8K HotpotQA, with 9.21% lower model prefill | 8K PG-19 perplexity rose from 10.8083 to 12.5966. 4K MuSiQue lost accuracy. |
| Exact launch tuning | 12.70–18.02% lower isolated sparse attention CUDA time and 0.49–0.63% lower full-reader prefill | Same attention policy, bitwise route and sampled model output parity, RTX PRO 6000. |

[Query placement](../../docs/research/QUERY_WINDOW_FLASH.md) · [Independent 4K and 8K transfer](../../docs/research/QUERY_WINDOW_TRANSFER.md) · [Native HotpotQA transfer](../../docs/research/LONG_HOTPOT_TRANSFER.md) · [Evidence ablation](../../docs/research/DISTANT_EVIDENCE_ABLATION.md) · [Evidence pinning](../../docs/research/ANNOTATED_BLOCK_ROUTING.md) · [Router coverage ceiling](../../docs/research/BLOCK_ROUTER_DISTILLATION.md) · [Layer budget](../../docs/research/LAYER_BLOCK_BUDGET.md) · [Kernel tuning](../../docs/research/SPARSE_KERNEL_TUNING.md)

Median prefill is synchronized wall time on an NVIDIA RTX PRO 6000 with weights loaded, warmed kernels, matching batch and context, and interleaved policies. It includes shortlist construction and the whole reader forward, including the selected output projection. Language perplexity uses held-out PG-19 token loss. Retrieval uses fixed supplied text, with paired intervals over question families conditional on three checkpoint seeds.

## Transfer and mechanism

- **Fresh MuSiQue.** At 4K the final query window recovered 6.77 points over protected shortlisting. At 8K it lost 6.25 points to the same baseline. The change across widths was −13.02 points [−24.22, −1.59]. Against full Flash, the final-window policy increased PG-19 perplexity at both widths.
- **Intact QuALITY articles.** Across 452 questions, full Flash reached 69.10% rotation-balanced accuracy, the final-256 window reached 66.59%, protected shortlisting reached 58.04%, and the locked output-selected layer schedule reached 58.78%. At 8,189 tokens the final window used 415.91 ms versus 453.37 ms for Flash. Its balanced choice NLL was 0.863 versus 0.820 for Flash. A richer first-pass rescue ranker fixed eight answers and broke eight with 117 reruns. The margin trigger fixed eight with 23 reruns. These replay costs model full reruns from the measured per-presentation timing curves.
- **Why attention mass can mislead.** The projected change equals missing mass times the difference between the retained and omitted projected mean values on fixed states. Adding retained keys can increase output error if their contributions used to cancel omitted values. Flash led by at most half a logit on 44.79% of fresh MuSiQue predictions at 4K and 86.46% at 8K. Less margin made the longer prompts sensitive to smaller logit changes. A compact mathematical certificate checked on 967,680 pretrained SmolLM2 query-head rows certified none at 95%, even though exact mass met that threshold on 39.40%.
- **Local GPU follow-up.** On SmolLM2-135M, eight-token summaries of omitted values lowered frozen projected error by 10.71% but recovered under 5% of the live NLL gap to dense, with an interval including zero. Allocating the same dense budget across key–value head groups reduced held-book error by 23.00% with four mixed layers and moved live perplexity from 13.99 to 13.91. Unrestricted groups reached 13.82, compared with 13.46 for full dense. These were eight held-out PG-19 books and an Apple M5 PyTorch prototype. Fused HPG latency and retrieval transfer remain open.

- **Head-group transfer candidate.** Replaying the original Llama attention audit at 512 dense layer–head pairs raised distant choice-query coverage from 75.43% to 78.71% with four mixed layers. The unrestricted configuration reached 86.76% using 29 mixed layers. Coverage uses the frozen dense trajectories. A live mixed pass is the next step for retrieval and latency.
- **Software bottleneck.** At a 4K MHA reference shape, materializing each shortlist separately copies 448 MiB of K/V per layer across all routed tiles, versus 32 MiB in the resident K/V bank. An ideal cache of complete identical lists removes 11.24% of requests on the measured grouped-query routes. Adjacent tiles share blocks more often, favoring fused indexed reads. These are structural byte counts and route overlaps.

- **Why a dense window can still lose information.** In a dense read on states propagated by protected sparse attention, restoring the dense key–value states removed 57.07% of projected error across eight SmolLM2 books. Restoring queries alone removed 32.32%. Queries mattered more in the first ten layers. Restoring values alone removed 54.32% of late-layer error. The state swap isolates the inputs to a dense read. [State-swap audit](../../docs/research/DENSE_READ_STATE_SWAP.md)

[Fixed Llama head-group replay](../../docs/research/HEAD_EVIDENCE_ALLOCATION.md) · [Shortlist reuse](../../docs/research/SHORTLIST_ROUTE_REUSE.md)

[QuALITY evaluation](../../docs/research/NATIVE_LONG_DOCUMENT_QA.md) · [Calibrated rescue ranking](../../docs/research/QUALITY_RESCUE_RANKING.md) · [Output geometry](../../docs/research/ATTENTION_MASS_AND_RECONSTRUCTION.md) · [Choice margin study](../../docs/research/DECISION_MARGIN_STABILITY.md) · [Real-state certificate](../../docs/research/PRETRAINED_MASS_CERTIFICATE.md) · [Omitted-block summaries](../../docs/research/OMITTED_BLOCK_SUMMARIES.md) · [Dense head groups](../../docs/research/HEAD_SELECTIVE_FLASH.md)

## Independent native-document check on Apple M5

On 48 questions from 24 separate intact QuALITY articles, SmolLM2-1.7B achieved 50.00% with fused dense SDPA, 45.83% with protected shortlisting, 52.08% with the final 256 dense queries, and 50.00% with the final 1,024 dense queries. These accuracies balance all four cyclic answer orders. Final-256's paired accuracy difference versus dense was +2.08 points [−8.33, +12.50], and four-choice NLL increased by 0.023. The Apple MLX gather prototype took 8.81 s at 8K, compared with 5.13 s for native dense. The corresponding peak allocations were 1,315.29 and 896.00 MiB above the resident model and input. This prototype missed the combined accuracy, loss and speed gate. [Full native transfer and timing](../../docs/research/QUALITY_SMOLLM2_TRANSFER.md)

## What remains after the HPG pause

The session account canceled the remaining exploratory HPG evaluations. The main audit and the completed HPG comparisons above were collected and verified before the pause. Six matched sparse-versus-Flash continuation checkpoints completed at 524,288 input tokens each. Slotting them into the two fixed runtime modes remains the direct test of sparse-specific training recovery. The placement intervention was only partly run. The component profile, variable-input-length comparison and prelocked 256-question 8K HotpotQA replication remain unscored. [Continuation receipts and parity checks](../../docs/research/SPARSE_ADAPTER_RECOVERY.md)

1. Score the six trained checkpoints under the two locked inference policies, with the train-by-inference interaction as the primary test. Retain the same PG-19, MuSiQue and HotpotQA inputs and all three seeds.
2. Replicate the 8K HotpotQA win on the staged 256 questions. Retain the same allocation and mirrored definition. A five-point effect would need about 1,149 independent question families at pilot variance. Both official training shards can add 406 title-disjoint balanced cases to the staged 256. The combined balanced total of 662 has about 59% estimated power for five points. The alternative 2,418-case available mix is 7.78% linked and has about 98% power for five points in that mix. A separate 2Wiki source can supply 336 balanced cases after excluding prior 2Wiki and HotpotQA material. Scope any claim to the target mix actually tested. [Candidate supply and power](../../docs/research/HOTPOT_REPLICATION_CAPACITY.md)
3. Compare head groups and whole layers at the same dense query-head budget on Llama. Include whole-reader RTX latency and memory, coupled with perplexity and retrieval. The local frozen four/eight/twelve-block allocation also needs a live Llama pass. Candidate selection belongs on disjoint development states. [Locked-budget head study design](../../docs/research/LLAMA_HEAD_FALLBACK_DESIGN.md)
4. Profile exact variable-width dispatch after output parity and report kernel and end-to-end effect separately.

These results support a paper about when precise routing and query placement preserve long-context evidence, with measured quality and runtime tradeoffs. The original same-holdout selective layer mask remains nine retrieval points behind Flash. The independent reader studies limit any claim of a general quality and speed improvement.

[Study design and power estimates](../../docs/research/LONG_CONTEXT_FOLLOWUP_DESIGN.md) · [Complete benchmark scorecard](../../docs/research/BENCHMARKS.md) · [Interactive course](https://www.raulv.dev/KAM/evidence.html#retained-mass)
