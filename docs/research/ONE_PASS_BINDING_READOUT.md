# Can one contextual state recover the two-order binding decision?

A short Llama prompt with explicit title rosters scored well after combining both A/B orders. A single global slot correction recovered few complete quartets from the raw logits. The two final hidden states define an average state $c=(h_{AB}+h_{BA})/2$ and a difference state $d=(h_{AB}-h_{BA})/2$. Any linear score decomposes into its shared center $w^\top c+b$ and its order-specific signed difference $w^\top d$. A correct mirrored sign alone allows the center to overwhelm a single decision. [Continuous mirror replay](EVIDENCE_BINDING_CONTEXTUAL_CONTROL.md#what-changes-when-the-margins-are-combined-first) · [Center and gap proof](AnswerOrder.lean)

A readout orthogonal to a captured center component has score shift bounded by its norm times the residual center's norm. Strict predictions in both orders follow when that center bound is smaller than the correctly signed difference. This statement is about an exact readout and a supplied residual bound. The experiment measures center drift on each shifted corpus. [Residual inequality](AnswerOrder.lean)

## Frozen comparison

Extract the last prompt state and A/B logits in both orders from untouched Llama 3 8B Instruct with the same explicit title-roster prompt. Use the prespecified 768 HotpotQA fitting quartets and 160 separate validation quartets. Inputs in the two 512-quartet holdouts cover unseen HotpotQA and 2Wiki article and language families. The reader sees the original request and note and the two titles. It receives no output beyond the hidden state. Keep test statistics sealed until validation locks every score and the primary head.

- Use the untouched A/B vocabulary margin as the first single-view reference. Lock a global slot offset on validation as a stronger reference.
- Fit the same 4,096-coordinate affine form with separate logistic losses, pooled logistic loss, and pooled loss with a convex penalty for the score on mean-centered pair centers. Share the same train-only center and scale for the learned arms. A constant offset sets the average training center to zero.
- Choose ridge per arm from four fixed values on complete validation quartets. For the center-penalized arm, choose the penalty from three prespecified values on that same validation set. Break equal accuracy by view NLL and fixed numeric grid order. Compare gradient residuals and fitted weight norms.

The primary arm is the locked center-penalized score. On each independent corpus, require at least **10 points** over the global-offset strict complete-quartet baseline and a positive paired article-bootstrap lower bound. Separately require balanced single-view accuracy no more than five points below the untouched two-pass pooled reference. Report marginal accuracy, complete quartets, average absolute center, signed gap, family intervals and warm first-decision time. A one-pass deployment computes the same single linear score from its actual presentation. The paired test computes both orders for comparison and bias diagnosis. The benchmark uses authored assignment notes over natural documents. [Previously frozen splits](NONLINEAR_QK_EVIDENCE_BINDING.md) · [Explicit-title prompt](EVIDENCE_BINDING_PROMPT_LAYOUT.md)


## Locked held-out results

The validation selection used ridge 0.0001 and center penalty 1.0. Its strict validation accuracy was 49.38%. All selected fits had gradient norms below $3.1\times10^{-8}$. The original test launches stopped before applying the lock because the in-memory model ID was a tuple and the JSON lock stored a list. The successful reruns compared the same serialized identities and reused the original numeric lock and frozen fixture. [Validation and test summary](../../results/nonlinear_qk_evidence_binding/one-pass-readout-summary.json) · [Scheduler record](../../results/nonlinear_qk_evidence_binding/one-pass-readout-scheduling.txt)

| Readout | HotpotQA complete quartets | 2Wiki complete quartets | HotpotQA individual presentations | 2Wiki individual presentations |
|---|---:|---:|---:|---:|
| Vocabulary A/B | 3.91% | 2.93% | 63.62% | 60.33% |
| Validation-locked constant | 0.59% | 1.56% | 59.81% | 60.08% |
| Learned separate view loss | 35.16% | 33.59% | 84.96% | 86.43% |
| Learned pooled loss | 4.88% | 2.54% | 71.88% | 66.75% |
| Learned pooled loss with center penalty | **40.23%** | **42.58%** | **85.25%** | **88.62%** |
| Untouched two-pass vocabulary pool | 73.44% | 86.52% | 90.28% | 96.34% |

The center-penalized score improved complete accuracy by **39.65 points [35.35, 43.95]** and **41.02 [36.91, 45.31]** against the validation-locked constant. Both gains survived resampling the 12 grammar families as a sensitivity check. Its individual-presentation gaps to the two-pass references were **−5.03 [−6.49, −3.56]** and **−7.71 [−8.84, −6.59]** points. Both exceeded the five-point allowed loss. The shared deployment gate therefore missed. This demonstrates conditional access to the binding signal with an affine readout of contextual states. The result does not establish that a learned Q/K interaction on frozen E5 has equivalent capability. [Numeric held-out scores](../../results/nonlinear_qk_evidence_binding/one-pass-readout-outcomes.json.gz)

The warm model-call envelope for 16 requests was 78.0 versus 133.0 ms on HotpotQA and 76.8 versus 131.3 ms on 2Wiki for one and two presentations. Both checks used the same vocabulary projection and timing harness. They isolate presentation counts and do not time a fused deployment of the new affine head. The feature weights come from the controlled fitting split. Results apply to the frozen title-roster task with authored assignment syntax.
