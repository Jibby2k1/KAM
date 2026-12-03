# Where does the answer change in the WikiSQL reader?

A residual state is the vector the model carries from one block to the next at each token. We copied selected states from a model run with full Flash attention into the same model run with protected attention. The words, answer order and weights were identical between the two runs. This makes it possible to test whether one state is sufficient to change what the protected reader does next. [Prior address and value experiment](WIKISQL_GOLD_FLASH.md#matched-oracle-results-on-all-48-pairs)

We used the same 48 held WikiSQL questions, three frozen fits, factual and changed tables, and genuine same-answer shams. We edited the evidence cell or the final answer query after decoder block 9, 17 or 25. Each edit had an equal-size sham at the same location, with its displacement turned to an orthogonal direction. A separate evidence control copied an equally wide background span at the same offset within its block. We measured the actual BF16 displacement, verified exact stock and self replays, and required the correct answer before and after the fact swap in both option orders. [Registered intervention and uncertainty](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/PROTOCOL.md)

The two geometric questions are where the represented fact changes and which dimensions the learned adapter emphasizes. To measure the first, we subtract the factual residual from the changed residual within each run. The Flash change defines a reference direction. The protected change has a part pointing along that direction and a remainder perpendicular to it. At the answer position the input token is identical across the two worlds, so that state's difference reflects the preceding context. The cell position also reflects its changed token identity.

To measure the second, we compose the adapter's learned value and output maps in the common residual coordinates. The singular spectrum shows how much squared map strength the first few directions carry. Measuring before and after continuation within the same seed avoids treating independently trained hidden coordinates as interchangeable. This describes the adapter's linear value-map geometry. The residual-patch effects separately measure what the full model uses on the task.

## What recovered answers?

The untouched protected computation followed **86/144** fact swaps and full Flash followed **106/144**. Copying the final query state after block 25 raised protected to **107/144**, versus **87/144** for the same-position norm-matched sham. The difference was **+13.89 percentage points** with simultaneous 95% interval **[+4.17, +23.61]** over the six registered contrasts. All three fits improved against their late sham. The late real patch also got 107/144 correct across both factual, changed and source-sham orders. Its two-option NLL was 0.25632, close to full Flash's 0.25572. [Patch-effect figure](../demo/media/wikisql-residual-patch.png) · [Full paired results](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/residual-patch.safe.json)

| Patch after decoder block | Evidence cell, Flash / sham | Final query, Flash / sham | Final-query change, points [simultaneous 95% interval] |
| --- | ---: | ---: | ---: |
| 9 | 86 / 86 | 87 / 87 | 0.00 [−9.72, +9.72] |
| 17 | 87 / 87 | 100 / 87 | +9.03 [−0.69, +18.75] |
| 25 | 87 / 87 | 107 / 87 | +13.89 [+4.17, +23.61] |

Every count is out of 144 question–seed pairs. Same-width background transplants yielded 85, 87 and 87 at the three sites. All 5,184 rotated sham comparisons matched the actual issued dose within 1% after BF16 casting. The mid-layer result has a positive point estimate and a simultaneous interval spanning zero. The late state was sufficient to bring the reader's aggregate score back to the full-Flash level. That state can carry information gathered by earlier layers and from other tokens.

A later donor-order crossing found that this transplant almost always carried the donor's realized A/B choice across opposite option orders. That narrows what the late rescue establishes about evidence use. [Donor-order intervention](WIKISQL_CIRCUIT_GEOMETRY.md#does-the-transplanted-state-carry-a-fact-or-a-choice)

## How the fact edit moves the hidden state

At the evidence cell, protected and Flash fact-change directions align closely after every measured block, with cosine **0.984–0.991**. At the final query, their alignment is **0.605**, **0.821** and **0.868**. The protected final-query change has **91–95%** of the Flash change's norm. Its component along the Flash direction reaches only **57%**, **76%** and **79%** of the Flash reference across the three depths. Similar change sizes can therefore coexist with substantially different directions at the answer position. The comparison pools same-case, same-fit dot products and energies. [Geometric panels and controls](../demo/media/wikisql-residual-patch.pdf)

## Geometry of the learned adapter maps

Although the whole value-to-residual map can have up to 64 singular directions, **2–5 directions carry 90% of its squared strength** across the 12 trained maps. That count stayed the same within each paired seed and block after endpoint continuation. The maps themselves moved by 27.5–58.6% of their original Frobenius norm. The score operators preserve a broader spectrum. Across the heads, 11–12 of 16 directions carry 90% of squared query–key score strength. This comparison concerns the learned linear maps in frozen residual coordinates. [Parameter figure](../demo/media/wikisql-learned-value-rank.png) · [CPU checkpoint verification](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/parameter_geometry_cpu.py)

| Adapter after block | Median directions for 90% of value strength, before and after | Median relative map change |
| --- | ---: | ---: |
| 8 | 4 → 4 | 57.8% |
| 16 | 3 → 3 | 42.7% |
| 24 | 3 → 3 | 40.8% |
| 32 | 3 → 3 | 29.3% |

HPG CPU job 54044611 reproduced the geometry directly from the three checkpoint pairs and checked their original parameter fingerprints. Across all three fits, the largest CPU versus loaded-GPU difference was 1.2 × 10⁻¹⁴ in normalized squared value-map strength and 8.3 × 10⁻¹⁵ in relative map change. [First fit](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/parameter-geometry-731201.safe.json) · [Second fit](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/parameter-geometry-731211.safe.json) · [Third fit](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/parameter-geometry-731221.safe.json)

GPU jobs 54042818–54042820 and reducer 54042821 completed on HPG. All 48 cases, every world and both mirrors reproduced the frozen stock margins and exact self-swap controls. The study used zero Bala GPUs. [Runner and evaluation protocol](../../scripts/replay_inputs/oracle_value_path/wikisql_residual_patch/PROTOCOL.md)
