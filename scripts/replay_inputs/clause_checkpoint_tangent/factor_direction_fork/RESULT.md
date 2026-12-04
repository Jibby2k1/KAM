# Allowing factor directions to change improves early accuracy

From the same 128-label checkpoint, allowing the factor directions to change improves strict accuracy by **+10.81 percentage points** at 512 labels, with a simultaneous 95% interval of **[10.45, 11.16]**. Direction-only updates beat norm-only updates by **+9.40 points [9.05, 9.76]**. Both contrasts pass the prespecified decision rule and are positive in all 12 fits. The estimated norm effect is **+1.41 points** and is descriptive. [Frozen prospect](PROSPECT.md) · [Safe aggregate](factor-direction.safe.json.gz)

| Update policy from 128 to 512 labels | Strict accuracy at 512 | At 2,048 after release |
| --- | ---: | ---: |
| Full updates | 97.37% | 98.81% |
| Direction only | 96.48% | 98.67% |
| Norm only | 87.07% | 99.09% |
| Hold both | 85.15% | 98.90% |

Each fork starts from the same model, preserved AdamW state and **74.77%** strict accuracy. All arms receive the same 12 further batches. At each step, the optimizer first proposes its ordinary update. The restricted arms then keep only the candidate direction or magnitude, or restore both to their starting values. The readout and optimizer moments adapt to the resulting trajectory in each arm. At label 512 all restrictions are released. The later measurements assess recovery under the original training policy.

The evaluation uses **36,864 fresh generated families** at unseen clause counts 8, 12 and 16. A family passes only when the correct pairing outranks its alternate in both joint relabelings. The direction effect averages over the two norm policies, and the norm effect averages over the two direction policies. Resampling preserves the pairing within each fit, length and gap stratum. As a descriptive check, giving both restricted matchers the full branch's matrix norm leaves direction-only at **96.62%**, versus **87.10%** for norm-only with the same stock scores.

The causal claim concerns these finite training policies in the saved factor coordinates. The experiment includes their downstream effects on the readout and optimizer moments. After release all four branches reach **98.67–99.09%**, which locates the advantage in early acquisition. Transfer of the result to natural text calls for separate evidence. [Checkpoint geometry](../RESULT.md) · [Native optimizer replay](../adamw_replay/RESULT.md) · [Vector figure](../../../../docs/demo/media/clause-factor-direction-fork.pdf)

The two original archive copies reproduce 36 native control checkpoints byte for byte. The separately bound fit ledger commits 108 fork checkpoints per replay. The pre-held seal was written before generating the new evaluation families. Held FP32 and reconstructed FP64 decisions agree on all families. The two independent safe aggregates share the decoded SHA-256 **087939747fdeef2d55dcd16990aa1b023d345d76c24571dc6857515a5afbac40**. Run the generated fixtures, then the source-pinned fit, seal and held phases from factor_fork.py to reproduce the study. [Pre-held seal](pre-held.safe.json) · [Figure renderer](plot_factor_fork.py)
