# Finite likelihood accounting on held text

The two frozen score edits change the terminal logit vector. For each edit, the actual observed-byte gain decomposes exactly into target correction \(\Delta z_y-\mathbb E_p\Delta z\) and movement cost \(D_{\mathrm{KL}}(p\|p_{\mathrm{edit}})\). The gain is the first term less the second. The same model weights, physical logits, labels and article or story rosters as the original matched comparisons are used.

## Pooled results

| Corpus | Edit | Target correction | Movement cost | NLL gain relative to stock |
| --- | --- | ---: | ---: | ---: |
| TinyStories | Affine | +0.001009 | 0.000762 | +0.000247 |
| TinyStories | Non-affine residual | +0.000458 | 0.000303 | +0.000155 |
| WikiText | Affine | +0.001237 | 0.003263 | −0.002027 |
| WikiText | Non-affine residual | −0.002514 | 0.003061 | −0.005576 |

Values are nats per byte. Each corpus gives equal weight to six frozen checkpoints. The TinyStories residual correction has adjusted interval [−0.000627, +0.001839], and its cost has [0.000031, 0.000877]. On WikiText the corresponding intervals are [−0.009729, +0.004675] and [0.000312, 0.009079]. These are secondary terms with simultaneous interval adjustment within each corpus. Corpus comparisons are descriptive.

The WikiText point estimates combine an unfavorable target correction and a positive movement cost. The correction is uncertain. TinyStories has substantially smaller movement than WikiText in these runs. Its nonlinear edit's lower movement comes with smaller favorable average correction than the matched affine arm, and their net held losses are nearly equal.

Each analysis reproduced the original paired score means and intervals from the exact owner-local data. Maximum absolute residual for the row-wise identity is below \(2\times10^{-12}\) nats. Both stock null checks yield exact zero. The original held decisions stand. [TinyStories paired likelihood test](../learned_text_score_direction/RESULT.md) · [WikiText frozen transfer](../frozen_wikitext_score_transfer/RESULT.md)

HiPerGator CPU jobs **53987801** and **53987803** produced the pooled checks. The initial diagnostics **53986928** and **53987682** stopped before opening their results because their owner directories inherited a group bit. The corrected directory settings allowed the unchanged stages to run. [TinyStories receipt](tinystories.safe.json) · [WikiText receipt](wikitext.safe.json)
