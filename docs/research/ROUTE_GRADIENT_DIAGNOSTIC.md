# Does endpoint supervision encourage the route to keep earlier evidence?

The training-prefix audit recovered the actual tokenizer offsets of the earlier bridge mentions. Every one of the 128 frozen training questions has a full bridge mention outside protected block zero. The bridge touches one block on 119 questions and two on nine. This makes direct block supervision testable without rewarding a block already kept by the protection rule.

The diagnostic uses a fixed hash-selected subset of four linked and four unlinked training questions, both answer orders, and all three original adapter initializations. Keep model weights fixed. Compare gradients of the explicit endpoint A/B cross-entropy and a direct block-selection loss on the same inputs and protected runtime. The latter gives credit to the combined softmax mass of the bridge blocks among the optional older blocks.

Tap layers 8, 16 and 24 immediately after the first three live-token adapter insertions. Compute scores at the first query of the final 32-token tile, as in the actual router. Group 16 consecutive keys, take the maximum of the four proxy logits per 64-token block, and keep the first, current and predecessor blocks outside the competing set. Use the normalized dot scale. Log exact Triton route hits separately from the differentiable PyTorch proxy.

A positive inner product between the two gradients means a sufficiently small endpoint-loss descent step decreases the differentiable route loss to first order. A negative value means local conflict. Report whole-adapter and individual adapter-group cosine similarity by question and seed. These are training-set, local derivatives. Changes in hard route membership and heldout retrieval require separate evidence.

With a single gold block and five optional slots, a missed gold key has at least five competitors at or above its probability. The log-loss floor is therefore \(\log 6\) under normalized exact proxy probabilities. [Top-\(k\) supervision proof](HardRead.lean)

## Results on the frozen HPG adapters

Across 48 views of eight training questions at the three fixed initializations, **34 gradient inner products were positive and 14 were negative**. The median whole-adapter cosine was **0.01295**. Positive counts by seed were 12, 10 and 12 of 16. The median cosine for linked views was 0.01196 and for unlinked views 0.01795. Thus an infinitesimal endpoint update more often points toward lower route loss on this fixed sample, but the normalized alignment is small and can be negative.

Actual initial protected routes hit an eligible bridge block for 3.52%, 10.48% and 5.01% of the observed heads at layers 8, 16 and 24. The auxiliary loss has no derivative into the final adapter, which is downstream of the measured route layers. These results establish a weak local relationship in the shared adapter parameters at initialization. The matched direct-route experiment separately tests whether actual routes and held-out accuracy change.

[Gradient summary](../../results/general_benchmarks_evidence_loss/route-gradient-summary.json) · [Three original gradient receipts](../../results/general_benchmarks_evidence_loss/route-gradient-outcomes.json.gz) · [Token-offset audit](../../results/general_benchmarks_evidence_loss/bridge-block-audit.json)
