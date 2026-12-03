# Predictive geometry on 48 held MuSiQue questions

The frozen evaluation selected 48 source groups by hash from the prospective project holdout. A separate CPU worker retained only a 256-token prefix per group. The token pack contains native passage material, the question and the answer cue. The Fisher worker receives no evidence or answer labels. It tests one Llama 3 8B Instruct query head at layer 16, with the prepared key bank, value bank, mask and model suffix fixed. [Frozen protocol](../FROZEN_EVALUATION.md)

The tied radial score and its expanded form agree to within \(3.38\times10^{-14}\) after subtracting the constant offset from the score discrepancy. They give identical terminal logits. The original output and causal prefix checks pass. The physical Fisher slope uses signed native forwards and the stock distribution’s Fisher norm on terminal logits. Each slope uses the same score RMS as the other arms in its view. The affine and complementary score subspaces each have width three.

| Physical contrast | Mean | Paired 95% interval |
| --- | ---: | ---: |
| Non-affine minus affine | −0.02053 | [−0.12196, +0.08818] |
| Non-affine minus key-energy residual | +0.01620 | [−0.08574, +0.12221] |

The mean physical slopes are 0.49132, 0.47079 and 0.45459 for affine, non-affine and key energy, respectively. The prespecified 0.5 finite score cap binds in every view at both requested RMS levels. The two requests realize the same edits with mean score RMS 0.03689, so the two rows in the receipt for primary and sensitivity encode one effective dose. Both paired intervals include zero. The outcomes measure predictive movement under a fixed intervention, without identifying support recovery or answer accuracy. [HPG job 54006625](assessment.safe.json)
