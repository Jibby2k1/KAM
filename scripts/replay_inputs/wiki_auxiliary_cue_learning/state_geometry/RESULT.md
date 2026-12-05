# The edited word reaches the prediction through its earlier position

On the same 996 WikiText examples, the widened-dot GRU's 28-dimensional state differs by about its full length at the edited word. Its mean relative displacement falls to **0.0884** at eight bytes and **0.00000213** at 24 bytes. The matched sham follows nearly the same trace. At the actual target, displacement averages **2.1 × 10⁻⁸**, close to the scale of float32 rounding. The projected write reaches the attention stack one step after the hidden-state update and also fades. The target is plotted separately because each target is a different distance from its cue.

[Full-dimensional displacement and frozen path interventions](../../../../docs/demo/media/wiki-auxiliary-state-geometry.png)

A GRU can pass a short-lived trace to the attention stack near the original word. That earlier input remains available later, including in the six-byte mixer with the same attention body. We separated this route from carrying the cue in the GRU state all the way to the target. Each source edit contributes in two ways. It changes the edited tokens' embeddings and the front-end features computed from those tokens. At frozen weights we form all four combinations and feed their sums into the shared causal attention body. We also restore the front-end features near the edit or restore only features farther into the prefix. The response to a matched sham is subtracted throughout.

| Frozen widened-dot models with cue-visible training | GRU front | Six-byte front |
| --- | ---: | ---: |
| Total cue effect | 27.356 [23.832, 30.880] | 23.780 [12.858, 34.703] |
| Raw embedding allocation | 17.366 [16.163, 18.569] | 14.293 [7.360, 21.226] |
| Front-end allocation | 9.990 [7.474, 12.506] | 9.487 [5.328, 13.646] |
| Restore front-end writes near the edited source | 0.406 [0.175, 0.637] | 2.272 [1.152, 3.392] |
| Restore only later front-end writes | −0.138 [−0.233, −0.043] | 0 [0, 0] |

Values are millinats per target byte, with paired 95% intervals across three seeds. The first two allocations average the component's incremental effect in both intervention orders and add to the total. The last two rows are separate interventions with the edited embeddings left in place. A positive value means restoring a contribution removed some of the cue penalty relative to the sham.

The two routes overlap substantially in these hybrid interventions. Applying only the edited recurrent contributions with clean raw embeddings increases the cue-specific loss by **19.416 [13.976, 24.856] millinats per byte**. If the raw embeddings are already edited, applying those same contributions changes loss by **0.564 [0.154, 0.974]**. The difference between increments is **−18.852 [−24.701, −13.003]**. The full-model cue response is therefore compatible with two partially substitutable earlier inputs to the attention body. The centered front-end trace at the target and later restoration are both tiny. The late restoration estimates are also small in the recurrent identity and SiLU KAM arms and have seed intervals crossing zero.

These are functional measurements for these fitted models and examples. Layer and head membership inside the decoder remain unassigned. The norm trace gives geometric evidence for rapid fading along this family of edits. It leaves global contraction, state-space topology, and training convergence open. Since this replay follows the main outcome on the same data, treat it as a targeted mechanism check. [Frozen replay design](PROTOCOL.md)

Lean verifies that the two allocations sum exactly, that the finite interaction equals the difference between incremental effects, and that a region whose vectors agree exactly has zero effect under a restricted restore. HiPerGator L4 array **54313523** verified the fixture and completed all three seeds. The stored aggregate losses reconstruct each original cue, sham, and clean loss per article. An initial replay had an overly strict cutoff by one byte. The corrected fixture covers the boundary, using the exact suffix-equality check from the original study. [Lean statements](FrontEndSwap.lean) · [Axiom audit](lean-verification.txt)

From the parent study directory, run `PYTHONPATH=. python state_geometry/report_geometry.py state_geometry geometry-replay.json` and compare with [the checked summary](geometry.summary.safe.json). Run `python state_geometry/plot_geometry.py geometry-replay.json figure.png` to regenerate the figure. The three compressed receipts contain only aggregate losses and geometric sums. [Original registered result](../RESULT.md)
