# Does predictive Fisher improve Adam's basis for retrieval?

The visible-cue reader has strongly aligned gradients across training hosts and an uneven predictive Fisher spectrum. This experiment changes the coordinates of Adam while holding the six score features, count receiver, objective, initial prediction, ridge penalty and fit exposure fixed. Each basis gets the same learning-rate choices on a separate calibration split. Adam in a Fisher basis gives a small endpoint gain and misses the registered advancement margin. [Visible-cue scores and conditioning](CAUSAL_MEMORY_CUES.md)

![Adam trajectories at registered rates, widened rates, and target prediction movement](../demo/adam-retrieval-basis.png)

## Fixed bases and ordinary Adam

The Fisher basis diagonalizes the expected next-token predictive Fisher at initialization. The second data-dependent basis diagonalizes covariance of the observed gradients grouped by fit host. A seeded orthogonal rotation and the original coordinates complete the controls. Adam sees the same full batch in 128 updates per seed. Everything is frozen before evaluation on the 112 archived development hosts and all 68,241 targets.

| Fisher-basis gain at step 128 | Registered rate grid | Wider rate grid |
|---|---:|---:|
| Over native Adam | +0.182 [+0.108, +0.260] | +0.190 [+0.106, +0.278] |
| Over host-gradient covariance basis | +0.059 [+0.038, +0.081] | +0.031 [+0.018, +0.044] |
| Over random basis | +0.312 [+0.177, +0.473] | +0.340 [+0.188, +0.526] |

Gains are millinats per target with paired host intervals over three fixed seeds. The registered margin was +0.500 in every endpoint contrast. Each of the twelve selections on the original rate grid chose 0.1, its highest option. The widened grid puts all choices in 0.1–0.4 within the full 0.003–1.6 range. All twelve overlapping calibration scores at rate 0.1 replay within 0.000000001 nats. The wider grid is an archived sensitivity check. [Registered traces](ADAM_RETRIEVAL_BASIS_RESULTS.json) · [Wider-rate sensitivity](ADAM_RETRIEVAL_RATE_GRID.json)

## Equal prediction movement

Another family targets 0.00001 nats of prediction KL on the fitting tape for each step. Four of twelve basis-by-seed cells each miss one exact step at the prescribed search limit, so the family fails its matching gate. Descriptively, Fisher gains +0.559 millinats per target over counts after one step and +2.976 after 128. Native Adam gains +0.498 and +3.408. A KL target requires movement even when there is little useful progress available in that direction. A KL upper limit that permits smaller steps is a distinct experiment.

Both HiPerGator arrays 55229584 and 55229814 complete in three seeds with zero Bala use. The observed improvement from adding causal cues is several times larger than the gain from choosing a Fisher basis within the same reader. The optimizer conclusion is specific to this fixed small reader and evaluation tape.
