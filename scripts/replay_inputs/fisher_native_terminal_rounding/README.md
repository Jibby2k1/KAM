# Isolate final-logit precision on the actual native readout

Reauthenticate six original all-layer byte-model checkpoints and their complete 256-window development baselines. The scoped terminal hook reproduces the original BF16 Flash forward exactly. It observes the literal BF16 activation and weight operands going into the last projection and computes their FP32 product with TF32 disabled. Comparing its pre-cast value and explicit BF16 recast isolates the final casting effect on the same native upstream stream.

| Shape direction at 0.025 radians | Common FP32 reference | Native operands, FP32 before cast | Native BF16 Flash |
| --- | ---: | ---: | ---: |
| WikiText even midpoint covariance | 0.000128 | 0.018749 | 0.082583 |
| TinyStories even midpoint covariance | 0.000051 | 0.019756 | 0.085366 |

Before the terminal cast, **73.86–80.92%** of the original midpoint gap disappears over the six seeds. Both corpora pass the registered bounded localization in **3/3** seeds. The exact recast gate passes in **0/3** per corpus. The largest scored bit mismatch is **0.01374%** and the largest unmatched recast midpoint residual is **0.103%** of the original gap. These observed residuals support bounded localization. A separately confirmed upstream contribution remains after preserving the projection in FP32.

The [aggregate](aggregate.json) includes the fixed-probability central and midpoint budgets, ordinary finite KL, both angles and both directions. A new independent verifier re-derives the four-term budgets and exact versus bounded decisions. This is a repeated development-only arithmetic diagnostic. All source text, logits, operands, weights and held data remain in their existing custody.

**HPG.** UF DSI L4 job `53773944` completes in **18 seconds**, with both frozen-corpus analyses following the generated B16 check. [Protocol](PROTOCOL.md) · [Signed admission](generated-admission.json) · [Independent verification](independent-verification.json) · [Source stage](e278-native-readout-stage.tar.gz)
