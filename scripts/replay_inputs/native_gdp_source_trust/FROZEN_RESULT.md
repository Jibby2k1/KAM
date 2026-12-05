# Why the signed gate lost on held GDP forecasts

A forecast revision can be large without being dependable. Here the signed term multiplies the forecast revision toward a candidate by a coefficient with magnitude at most one. A bound on the coefficient still allows the contribution to grow with the revision. In the held GDP comparison the two 2020 shock quarters dominate much of the difference. The frozen readout replay keeps the other computation and model weights fixed. [Original matched comparison](RESULT.md) · [Regime and magnitude figure](../../../docs/demo/media/frozen-gdp.png)

| Scope | Original signed | Capped signed term | Removed signed term | Original GRU |
| --- | ---: | ---: | ---: | ---: |
| All held quarters | 0.78709 | 0.67243 | 0.67433 | 0.67470 |
| 2020 Q2 and Q3 | 2.0501 | 0.7251 | 0.7053 | 0.8494 |
| Other quarters | 0.6899 | 0.6684 | 0.6719 | 0.6613 |
| Revision at least 2 annualized growth points | 0.8086 | 0.6558 | 0.6654 | 0.6362 |

Log loss is in nats per forecast pair. The cap was picked on development and clips the revision input to one annualized growth point at the signed readout only. Its mean improvement over the original signed gate is **0.11467 [−0.00264, +0.29749]** with four-observed-quarter bootstrap blocks. Scaling the complete logit with a development-chosen factor of 0.125 gives **0.69032**, while capping retains **0.67243**. The corresponding globally scaled GRU gives **0.68783**. No result establishes superiority over the GRU. The regime and magnitude rows are diagnostic.

Across the two shock quarters, the signed gate’s mean confidence on errors is **89.99%** and falls to **57.85%** with the cap. For models trained with the provenance error values masked, the same cap lowers held loss from **0.77428** to **0.66804**. Both results tie the failure to the magnitude of the signed revision term in this fitted system. The cap is a postmortem intervention on the original test, and says little about its benefit on a new benchmark. [Quarter calibration](quarter-calibration.json) · [Aggregate frozen results](frozen.json)

The checkpoint replay locates the problem during training. At update 64 the original signed gate reaches **0.83473** nats per pair, versus **0.67484** after capping. At update 128 the original rises to **0.89600** while capping gives **0.67003**. The same saved weights and original test are used at every age. [Checkpoint trajectory](cap-trajectory.json)

The endpoint replay reopens the 20 original checkpoints per architecture and checks their fit-ledger hashes. Full outputs and the original frozen erasures agree bit for bit. Independent CPU refits reproduce the frozen summary and figure byte for byte. From the original replay package, run:

```sh
shasum -a 256 -c FROZEN.sha256
python -BWerror frozen.py /path/to/tapes /path/to/models /tmp/frozen.json
python -BWerror quarter_calibration.py /path/to/tapes /path/to/models /tmp/frozen.json /tmp/quarter-calibration.json
python -BWerror cap_trajectory.py /path/to/tapes /path/to/models /tmp/trajectory.json
python -BWerror frozen_plot.py /tmp/frozen.json /tmp/gdp.png --trajectory /tmp/trajectory.json
```

The magnitude bound is verified in Lean. [GDP midpoint and signed-term bound](Midpoint.lean) · [Frozen analysis design](FROZEN_DIAGNOSTIC.md) · [Independent NOAA track revisions](../nhc_track_revision_trust/RESULT.md)
