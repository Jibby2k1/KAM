# Does fitting exact support differences improve answerability ranking?

Dedicated pointwise answerability supervision reduced confidence and produced many BF16 ties. A lexical scorer could still rank complete contexts above incomplete ones on the native panel. Train both pointwise and paired losses on the same exact interventions, so the supervision can credit the evidence difference within each question. [Dedicated fit](NATIVE_SUFFICIENCY_TRAINING.md#matched-hpg-results) · [Lexical control](NATIVE_SUFFICIENCY_LEXICAL_CONTROL.md) · [Readout-precision experiment](SUFFICIENCY_READOUT_PRECISION.md)

From the prior native-only training split, replace one annotated missing support with a same-length publisher distractor. Require no literal witness for the removed support in another candidate passage. Both label orders must share all tokens outside the edit at matched width. Move the same evidence section between early and late positions at both 4K and 8K, preserving the token multiset within width. This input changes the earlier fixture's supervised training only. The native test and the 60 exact-deletion holdout pairs keep their IDs and tokens.

The CPU gate asked for at least 24 cases at each of two and three hops. Job 53293595 certified 27 per depth, 54 unique fitting pairs. Precompute a balanced 128-step schedule with all four width-and-position layouts equally represented within depth. Reuse the same three warm protected evidence checkpoints, exact PG-19 windows, Flash KL teacher, paired prompts, AdamW reset, and optimization settings in all arms.

Compare the matched base loss, independent label CE at weight 0.25, and paired CE on half the sum of the four signed label margins at weight 0.25. Compute each signed margin from the difference of the two frozen output rows in FP32 on a BF16 hidden state. For the four long-context forwards, recompute activations during backpropagation using nonreentrant checkpointing. Require all three pilots to match exposure and run both widths before the complete fits. [Paired derivative and threshold properties](EvidenceLoss.lean)

Evaluate strictly matched output scores and paired rank on both readers, the 116 native pairs at 4K and 8K, and the 60 exact-deletion pairs at compact 1K, early 8K and late 8K. Keep PG-19 fixed. The primary comparison uses the factored FP64 readout on the 8K late exact-deletion panel with protected inference. Require rank at least 60%, interval above 50%, and a paired advantage over both the base model and the independent pointwise arm with lower 95% bounds above zero. Require at least two seeds above chance. Report the 36 cases without a duplicate literal witness separately and keep native strict and fair-tie accuracy beside the rank metric. A within-pair rank score and a single-context answerability cutoff solve distinct tasks.

[Frozen input certificate](../../results/general_benchmarks_evidence_loss/paired-sufficiency-fit-manifest.json) · [Eligibility receipt](../../results/general_benchmarks_evidence_loss/paired-sufficiency-input-audit.json)

## Matched HPG results

All nine fits and evaluations passed the training-exposure, held-out-family, checkpoint and precision checks. The 8K late protected factored-FP64 primary rank was 58.89%, an 8.89-point difference versus chance [−0.85, +18.25]. It fell short of the 60% target and had a −3.33-point estimate against the matched pointwise loss [−12.07, +5.08].

| Rank of intact over edited, factored FP64 | No auxiliary gradient | Pointwise | Paired |
| --- | ---: | ---: | ---: |
| Protected, exact compact 1K | 64.44% | 66.67% | 66.11% |
| Protected, exact early 8K | 51.67% | 54.44% | 62.78% |
| Protected, exact late 8K | 53.33% | 62.22% | 58.89% |
| Protected, clean exact late 8K | 48.15% | 62.96% | 60.19% |
| Flash, exact late 8K | 49.44% | 61.11% | 58.89% |
| Protected, native 116 at 8K | 50.86% | 53.45% | 47.70% |
| Flash, native 116 at 8K | 55.17% | 56.61% | 52.59% |

On the exact late 8K protected holdout, correct rejection was 2.22%, 35.56% and 21.11% for the three arms respectively. The corresponding intact acceptance was 98.89%, 78.89% and 86.11%. Both-version correctness was 1.67%, 18.89% and 8.89%. The paired objective's higher absolute margins did not improve the shared decision as much as pointwise supervision. At 8K the protected PG-19 perplexity was 11.8713, 11.8703 and 11.9117. Fits took 712 to 720 seconds with peak allocated memory 53.41 GiB each. [Full results and intervals](../../results/general_benchmarks_evidence_loss/paired-sufficiency-summary.json) · [21 numeric fit, pilot and evaluation receipts](../../results/general_benchmarks_evidence_loss/paired-sufficiency-outcomes.json.gz)
