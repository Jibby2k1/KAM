# Guarded TabFact prefill on 48 fresh tables

A strict pooled-margin guard restored every measured ordinary-full sign and tie on the 48 fresh exact-grid-distinct tables. Cache reuse alone changed **120/1,185** repeated pooled outcomes across **40/395** distinct claims. The guard changed **0/1,185** and skipped **195/609 (32.02%)** unchanged B4/B2 full replays. It took **9.99%** longer in the paired median table ratio, with a 95% interval of **−21.23% to +4.59%** for the reduction. The study passes the held pooled fidelity and skip gates and misses the speed gate. [Aggregate](receipts/summary.json) · [Frozen protocol](source/PROTOCOL.md)

| Path | Median synchronized time per table | Median incremental tensor allocation |
| --- | ---: | ---: |
| Ordinary full | 411.69 ms | 184.50 MiB |
| Shared prefix | 139.59 ms | 306.37 MiB |
| Shared prefix with guarded full replay | 368.30 ms | 306.37 MiB |

The tabulated medians are computed for each route. The registered comparison takes the median of the paired per-table ratios. They can give different orderings. The guard's paired incremental allocation was **53.98%** higher than ordinary full. It changed **849/4,740** raw logit values and **36/2,370** individual-view signs or ties. The pooled fidelity endpoint averages two aligned views before the decision. Actual fallback outputs matched all **3,240** measured ordinary logits for their groups, and the inline cache probe matched all **4,740** values from the independent shared route.

The rule executes a cached probe for every group and accepts it when all its pooled absolute margins strictly exceed **0.375**. Otherwise it reruns the original batch, with the same input, positions, padding, and label order. The threshold is the largest difference seen on 16 separate commissioning tables. The fresh held fixture checked the two source cohorts' exact grid separation. A zero-event calculation gives a one-sided 95% upper bound of **6.05%** for the probability of a table-level mismatch under independent identically distributed tables. The measured result covers the fixed pool and runtime. [Calibration](source/commissioning-decision.json) · [Source geometry](source/geometry-receipt.json) · [Generated numerical canary](receipts/hpg-generated-canary.json)

HPG job **53730869** completed in **3 min 50 s** on one Joel RTX PRO 6000. The test is unlabeled and evaluates numerical decision fidelity. Same-cut reuse remains the measured exact speedup. [GPU accounting](receipts/accounting.txt) · [Same-cut comparison](../tabfact_shared_table_prefix/README.md)

Run `python3 -B verify_public.py` to independently check content bindings, the paired metric endpoints and the registered gates.
