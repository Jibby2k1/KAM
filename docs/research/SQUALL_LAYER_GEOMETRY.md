# Where do fact edits begin to share a direction?

When one table cell changes the correct answer, track the change in the answer-position state for each candidate. Subtract the old candidate's response from the new candidate's response. This makes a contrast that responds to evidence changing which answer is correct. Fit an axis by averaging these contrasts on 24 SQUALL articles. At each sampled block, ask how closely the contrasts on 32 different articles align with that axis. Run the same measurement with a sham edit and with an equal-norm signed permutation of the axis. The 32 test articles already served in the causal intervention study. Each estimate pairs three frozen endpoints by article. [Earlier state transplant and cohort](SQUALL_SUBSPACE_TRANSFER.md)

![Fact-edit alignment is near zero at block 8 and high from block 16 onward. Sham and signed-permutation alignments remain near zero.](../demo/squall-layer-geometry.png)

| Decoder block | Protected genuine minus sham cosine | Flash genuine minus sham cosine |
| ---: | ---: | ---: |
| 8 | −0.009 [−0.085, 0.066] | 0.028 [−0.042, 0.099] |
| 16 | 0.674 [0.550, 0.784] | 0.725 [0.632, 0.812] |
| 24 | 0.762 [0.624, 0.883] | 0.821 [0.717, 0.920] |
| 32 | 0.745 [0.614, 0.858] | 0.816 [0.723, 0.907] |

The prespecified block-16 result also gives the scale of the representation. One direction captures 54% of the squared genuine response norm on average in protected attention and 58% in Flash. The independently fitted protected and Flash axes have cosine 0.9986–0.9988 across the three endpoints at this block. The agreement concerns the direction in the paired model's shared residual coordinate system. It gives no information about whether earlier layers encode the fact in a more dispersed or nonlinear form. The four sampled blocks localize the first observed alignment to the interval from 8 to 16. [Complete aggregate, control values and paper-paired intervals](SQUALL_LAYER_GEOMETRY_RESULTS.json)

The state transplant established that movement along this axis can change the answer in the SQUALL intervention. The layer profile shows where the corresponding direction becomes reproducible across articles, for both attention modes. Both measurements use factual and edited inputs. Inferring the correct intervention from a single input is a separate prediction question. [Scientific next-token comparison](SCIGEN_LINKED_CONTINUATION.md)
