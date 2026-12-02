# E394 · Align frozen query and key features for an exact address task

A supervised low-rank alignment reads the same frozen post-normalization Q/K features as E377, with a separate inverse rotary-position transform and fit-only whitening. There are 20 checkpoints from four model families and five paired seeds. Carrier generation is fresh and fit/calibration/assessment alias pairs are disjoint within E394. The entities and pairs were familiar to the frozen backbone. All 20 fits select rank eight in the registered calibration, including wrong-key and position-only controls. [Separate protocol and controls](stage-v1/PROSPECTIVE_E394.md) · [Frozen calibration summary](E394_FROZEN_SELECTION.safe.json)

| Held literal address metric | Aligned Q/K | Wrong-context keys | Position only | Raw cosine |
| --- | ---: | ---: | ---: | ---: |
| Strict correct rows | 16.91% | 16.91% | 16.26% | 16.11% |
| Address NLL (nats) | 1.87294 | 1.87169 | 1.88307 | 1.79180 |
| Complete 16-view contexts of 2,880 | 0 | 0 | 0 | 0 |

Uniform six-way NLL is 1.79176 nats. All registered complete-case contrasts are zero in this panel. Holding each of two queries fixed while reversing the requested candidate keys gives **0/2,880** complete key-following contexts. The alignment also solves **0/1,440** complete two-form glossary contexts. The exact symbolic reader solves every tested literal and individual glossary-form context. This separates cue availability from learning a portable address using this particular frozen feature carrier. The tested methods fail their two registered gates. The result does not establish a limit for arbitrary feature or model classes. [Exact aggregate](held-result-v1.safe.json) · [Scoped basis and shared-key proof](../alias_metric_basis_lean/README.md) · [Prior exact-address value rescue](../frozen_alias_address/README.md)

Twenty fits were frozen before either new held role was created. Original Joel L4 job 53834368 retains the first three complete slots. A fresh UF DSI generated canary 53836297 verified the same environment, and UF DSI L4 array 53836543 completed the remaining 17 slots. CPU grader 53836548 verifies all 20 score hashes and identity commitments before opening either new held role. The earlier E301, E322 and E377 final outcomes stay outside the experiment.
