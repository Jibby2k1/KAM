# E202 · Gate whole-reader fidelity before timing compaction

The three assigned Llama readers use the same 27 generated checkpoint, seed and view combinations. Four arms cross physical masked or compact carriers with stock or restricted BF16 reductions. All **3,564** actual mask and position checks pass. Each fixed arm repeats exactly, and changes to hidden carrier IDs have no effect.

| Aligned comparison | Practical cases passed / 27 | Greedy changes / 270 | Maximum word NLL change |
| --- | ---: | ---: | ---: |
| Stock compact vs stock physical | 10 | 16 | 0.22699 |
| Restricted compact vs restricted physical | 11 | 13 | 0.24999 |
| Restricted compact vs stock physical | 12 | 9 | 0.27442 |

The joint gate requires every case to preserve all greedy token choices and have at most **0.125** nats of word NLL difference. Exact target-logit parity separately fails in all 27 comparisons for each contrast. Greedy changes occur near the reference leaders and change zero whole-word correctness decisions in this generated panel. The output differences still fail the registered criterion. Timing is withheld and native inputs are outside the interface. GPU **53746795** completes in **1:12**. [Sealed fidelity summary](receipts/gpu-summary.json) · [Exact logical geometry and runtime controls](overlay/PROTOCOL_E202.md)

For replay, combine the unmodified [E192 source](../lambada_projection_shape_audit/README.md) with the [E198 overlay](../lambada_bf16_reduction_policy/README.md) and then this `overlay`. Verify the inherited and current manifests before running the [separate generated command](overlay/REPLAY_E202.md).
