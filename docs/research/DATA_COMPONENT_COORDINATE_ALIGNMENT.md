# Do aligned coordinates repair a mixed checkpoint?

Fitting an orthogonal boundary map recovers part of the output-table
transplant penalty on development text and congressional reports.
The output-only hybrid remains worse than the intact replay checkpoint
on all three evaluated roles. The fitted decoder transplant increases
loss further on congressional reports.

| Output-table transplant | Raw loss above replay | Fitted loss above replay | Recovered loss [simultaneous interval] |
| --- | ---: | ---: | ---: |
| Development | 0.02815 | 0.02192 | +0.00624 [+0.00237, +0.01172] |
| Congressional reports | 0.02843 | 0.02170 | +0.00673 [+0.00214, +0.01403] |
| Federal Register | 0.02822 | 0.02221 | +0.00601, interval includes zero |

Values are bits per byte. The fitted output map also beats mean shift
alone on development. Reversing the fitted rotation increases the
penalty for every component in all three roles. On congressional
reports the fitted decoder incurs 0.00638 more loss than the
raw decoder transfer, with joint interval [0.00194, 0.01293].

![Mixed checkpoint loss after raw, mean-only, reverse and fitted alignment](../demo/component-coordinate-alignment.png)

We fit both mean shifts and the orthogonal rotations on paired
activations from the same 48 fit hosts, then measured activation
reconstruction on 48 disjoint fit-audit hosts. The output map
reduces RMS reconstruction error from 0.755 to 0.597 logit-state
units averaged over seeds. The input error moves from 0.0161 to
0.0147. A decoder swap uses a map at each boundary. The reverse
control keeps the fitted centering and reverses the direction
of the rotation. Raw transfers reproduce the earlier replay.

These results identify a coordinate-sensitive component of
the output mismatch. The separation between improved activation
reconstruction and residual task loss motivates measuring how
the alignment acts on predictive directions. The data are
already opened and used here to localize a mechanism. HPG
job 55042050 completed all three seeds. Both bootstrap
aggregation routes agree on all 27 simultaneous intervals.
[Complete effects and fit audit](component-coordinate-alignment-aggregate.json)
