# Absolute position and visible prefix are separate variables

The earlier width comparison found that moving the exact same 128-token input from positions 0–127 to 384–511 substantially increased loss. The following diagnostic uses 64 previously evaluated targets per document in the 18 held source documents. It keeps words fixed while testing different absolute offsets, then keeps absolute positions fixed while replacing or reordering the prefix. It is an exploratory follow-up on opened targets. It does not reopen the registered memory result. [Protocol](PROTOCOL.md) · [Earlier result](../RESULT.md)

## What the masking check establishes

With identical positions and weights, an attention head's normalized weighted output depends only on visible keys and their values. If a crop agrees with the masked model at each layer on the visible positions, composition preserves that agreement. Lean verifies both finite statements and proves a sharp upper bound on possible signal paths through stacked local layers. With depth L and a per-layer causal radius r, a token can be reachable from as far as L × r positions earlier. The statement concerns reachability in the attention graph. This control tests whether the concrete fp32 runs satisfy the same implication to numerical tolerance. It does not equate the shifted crop with an unshifted crop. [Lean proof](PositionMask.lean) · [Axiom audit](lean-verification.txt)

These interventions separate two variables that can both matter in streaming language models. Retaining early KV entries can stabilize sliding-window prediction, and relative attention biases change length behavior. These are separate mechanisms from the direct lexical cache tested here. [StreamingLLM at ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html) · [ALiBi](https://arxiv.org/abs/2108.12409)

## Results

Each comparison uses the same 1,152 target tokens from 18 documents. Values are changes in next-token loss, in nats per token. Brackets are paired 95% intervals from resampling whole documents.

| Intervention | DistilGPT-2 | GPT-Neo |
| --- | ---: | ---: |
| Shift the same short input from offset 0 to 64 | +4.716 [4.467, 4.962] | +1.006 [0.913, 1.102] |
| Shift to offset 128 | +4.757 [4.482, 5.048] | +1.151 [1.043, 1.274] |
| Shift to offset 256 | +3.926 [3.700, 4.174] | +1.489 [1.379, 1.615] |
| Shift to offset 384 | +4.174 [3.925, 4.436] | +1.677 [1.578, 1.784] |
| Give native 512 tokens instead of native 128 | −0.112 [−0.167, −0.063] | −0.131 [−0.186, −0.078] |
| Replace the first 384 tokens with an earlier same-document prefix at length 512 | +0.025 [−0.031, 0.078] | +0.039 [−0.016, 0.094] |
| Exchange the oldest two 128-token blocks at length 512 | +0.003 [−0.007, 0.013] | +0.001 [−0.005, 0.006] |

The interventions show that the learned absolute positions can make the short input much harder to use even when its tokens are unchanged. Both prefix-content intervals include zero for each backbone. The donor comes from the same document and keeps the latest 128 tokens, so this comparison leaves open whether more targeted evidence removal would produce larger effects. [Figure and interactive companion](https://www.raulv.dev/KAM/research-archive.html#distant-local-read)

Both captures reproduced the parent native and aligned outputs within 0.000002 maximum absolute log-probability error. For the masked-prefix versus aligned-crop check, DistilGPT-2 passed the registered 0.0002 per-token tolerance (maximum 0.0000954). GPT-Neo failed (maximum 0.018015), despite a signed mean loss difference of only 0.000011. The magnitude of this numerical discrepancy is small relative to the observed shifts, and exact mask/crop equivalence remains unverified for this runtime. The offset-dose comparisons use two unmasked crops and the same target. [Full metrics and per-document errors](position-results.json) · [Turin L4 job receipt](job-receipt.txt) · [Scorer replay](cpu-replay.txt)
