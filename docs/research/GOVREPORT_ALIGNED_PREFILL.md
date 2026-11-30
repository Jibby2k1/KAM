# Share only verified-shape perplexity prefixes

Grouping every same-origin prompt reduced GovReport scoring time and moved some token losses by up to 0.66 nats. In a separate eight-report trace, untouched Llama produced identical sampled states and token scores using a 4,096-token input and the first 4,096 rows of its natural 8,192-token extension. Test the narrower reuse rule on new reports and all three frozen checkpoint types. [Unrestricted reuse results](SHARED_PERPLEXITY_PREFIX.md#measured-speed-and-token-level-differences) · [Layer trace protocol](GOVREPORT_PREFILL_NUMERICS.md)

Run three execution schedules on 32 further reports of at least 8,193 tokens, disjoint from the earlier 24 throughput reports and eight traces. The reference keeps separate 4K and 8K calls. The identical-input arm combines requests with exactly the same origin and end. The aligned arm also obtains a 4,096-token input from an otherwise required 8,192-token prefill at the same origin. Every other shape runs independently. Keep target positions and each original vocabulary projection chunk independent in all three schedules. Keep the original full Flash backbone, explicit live adapters and BF16.

Across all 200 report plans, these schedules use 10,616,647, 9,408,977 and 7,872,977 logical prefill rows, respectively. The second removes 11.38%, and the third removes 25.84%. Report measured synchronized timing with warmed resident models, incremental peak allocation, exact token-score matches, maximum token NLL deviation and aggregate perplexity shift. A useful replacement requires **every token loss to match exactly**, a paired median time reduction of at least **15%**, and p95 at or below the separate reference for each checkpoint type. The exact-arithmetic causality proof applies to every prefix. The bitwise BF16 criterion is measured on the tested shapes. [Prefix equivalence in Lean](PerplexityWindows.lean)

## Exact scoring on the 32 reserved reports

Across all three checkpoints, every scored token loss matched exactly. Each checkpoint compares **555,010 targets** at each cap in both repeats, or **2,220,040 scores** per schedule. The aligned rule passed the pointwise fidelity, paired median savings and p95 gates on the RTX PRO 6000. Identical-width reuse alone preserved fidelity and saved 7.3–7.8% at the paired median.

| Checkpoint | Separate p50 / p95 (s) | Aligned p50 / p95 (s) | Paired median reduction | Aligned incremental peak p50 |
|---|---:|---:|---:|---:|
| Untouched Flash | 3.81 / 13.53 | 2.93 / 9.76 | 23.29% | 0.97 GiB |
| Live soft | 4.44 / 15.94 | 3.45 / 11.71 | 22.30% | 4.07 GiB |
| Live top four | 4.42 / 15.87 | 3.44 / 11.67 | 22.24% | 4.07 GiB |

Resident-model incremental peak allocation was essentially the same before and after reuse. This result applies to the restricted scoring workload, matched report origins, observed checkpoint variants and exact pinned GPU stack. Requests outside the contract keep separate calls. The throughput effect appears in all three checkpoint types. [Signed timing and fidelity summary](../../results/general_benchmarks_evidence_loss/govreport-aligned-prefill-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/govreport-aligned-prefill-scheduling.txt)
