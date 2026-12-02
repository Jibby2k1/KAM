# When a single O*NET threshold can fix both views

E237 reopens the authenticated E220 scores inside separate CPU custody to diagnose the original held comparison. It uses both original 96-pair roles, all seven frozen readers, and the once-presented known and absent views. All original joint counts reproduce exactly.

| Jointly correct on held | Untouched | KAM, three seeds | Dot, three seeds |
| --- | ---: | ---: | ---: |
| Frozen calibration threshold | 15/96 | 44/288 | 51/288 |
| Best held threshold on the original grid | 19/96 | 48/288 | 51/288 |
| Best held shared threshold at any confidence endpoint | 19/96 | 57/288 | 51/288 |
| Each pair may have its own hindsight threshold | 33/96 | 98/288 | 84/288 |
| Known owner ties or ranks below another owner | 41/96 | 129/288 | 137/288 |
| Correct owner ranks first and absent confidence is at least as high | 22/96 | 61/288 | 67/288 |

Each hindsight shared threshold is specific to one checkpoint and chosen with held outcomes. These are ceilings for this readout. On the original grid, recalibration can improve four of 288 KAM decisions and none of 288 dot decisions. Even an independent threshold for every KAM pair leaves 190/288 failing because the known owner is misranked or the absent view is at least as confident. The paired feasible count falls from 126 to 98 in KAM and from 125 to 84 in dot between calibration and held. This comparison uses independent occupation families across roles. It describes where scores fail and leaves the cause of the shift open.

A pair with correct unique known top and positive confidence b succeeds precisely for thresholds in [a, b), where a is the absent confidence truncated below at zero and set to zero for a tie. E237 compares an exact endpoint sweep with direct evaluation of every endpoint. It checks every original selected count, and the calibration maximum on the original grid equals the original frozen count. No held threshold is selected for a deployed reader.

[Protocol](PROTOCOL.md) · [Count-only result](aggregate.json) · [Original matched reader](../onet_knownness_reader/README.md)

HiPerGator UF DSI CPU job **53759709** completed in **5 seconds**. Run `shasum -a 256 -c SHA256SUMS` to verify the public package. For a generated fixture, run `PYTHONPATH=../onet_knownness_reader/source python3.11 -B diagnose.py --fixture-only --output /tmp/e237-fixture.json` from this directory and compare with `generated-fixture.json`. Reconstructing the held counts requires the original protected scores and scorer joins.
