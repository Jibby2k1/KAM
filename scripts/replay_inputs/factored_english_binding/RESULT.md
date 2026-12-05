# What the reader learns when role and decision are separated

A reader that learns to identify assignment words and applies a separate keep-or-switch rule solved all eight cue variants for every one of 512 held article pairs in all eight fits. The same architecture trained only with the correct article solved 81.49% of complete families. The gain was 18.51 percentage points, with a 95% paired-seed interval of [14.97, 20.95]. The second held role contained 102 families and gave 100% versus 83.33%, a gain of 16.67 points [13.73, 18.63]. These intervals resample paired fits on fixed held families.

[See the learning curves and score geometry](../../../docs/demo/media/factored-english-binding.png) · [Protocol](PROTOCOL.md)

## What moves in the geometry

The horizontal axis is the learner’s difference in score between the two articles. The vertical axis is the signed output of the keep-or-switch classifier. The product determines which article the final decision selects. Crossing either axis reverses the choice. Crossing both preserves it. The classifier has a fixed score of +0.8 or −0.8 on the two instruction phrasings. Training moves the article scores farther from zero. Complete held accuracy for the span-supervised reader rose from 39.84% before training to 87.87% at step 16 and reached 100% at step 32. The endpoint-supervised arm reached 78.81% at step 16 and 81.49% at step 128.

With frozen held weights, exchanging the rule output, fixing it to a positive constant, or removing the article-score difference each brought complete-family accuracy to zero. Supplying the exact article factor with the learned rule gave 100%. The span-supervised reader’s highest-scoring word pair exactly identified both assignment words across all four pre-rule views in 75.39% of families. Multiple word-pair hypotheses can contribute to the same article score, so complete answer accuracy alone overstates exact span recovery.

## What survives a wording change

| Note wording, 512 held families | Endpoint labels | Assignment-span labels |
| --- | ---: | ---: |
| Original notes | 81.49% | 100.00% |
| Explicit ordinal wording, first role statement first | 55.27% | 58.59% |
| Same ordinal wording, second role statement first | 0.00% | 0.00% |
| Second role statement first, with the rule score deliberately flipped | 54.88% | 58.20% |

The two ordinal rewrites preserve the question, article assignments and correct choice. The first rewrite changes the wording and preserves the reader’s expected order. The second also reverses the two role statements. The additional collapse and the recovery under a deliberately flipped rule expose a systematic reversal in the article-assignment stage. The assignment reader uses literal name spans and assumes a monotone relation between the printed names and role words. These are controlled English notes around held HotpotQA passages. Establishing transfer to native evidence and indirect references requires a separate test. The earlier frozen embedding heads used different observable inputs, so the within-architecture comparison here is span supervision versus endpoint supervision. [Earlier embedding geometry](../natural_e5_three_factor_binding/RESULT.md)

## Verification

Two independent CPU runs produced identical pre-held fit locks and identical held aggregates. The fit lock SHA-256 is `65e628e081171a0b8c1def587eb0a1f8da1547ccaada0f7a900ff4355e2ada62`. The decompressed [aggregate](held.safe.json.gz) has SHA-256 `b25dfe92c67d3af2f6846d84e81d21466b8f987201342d5f999728932f25a9d6`. The aggregate has no passage strings or individual example rows. [Figure source](plot.py)

[RuleProduct.lean](RuleProduct.lean) proves five exact statements for scalar article and rule scores, including the positive decision regions and consequences of rule exchange and evidence removal. Lean 4.23.0 with Mathlib compiled the file with warnings treated as errors. The [axiom audit](lean-axioms.txt) records the dependencies.
