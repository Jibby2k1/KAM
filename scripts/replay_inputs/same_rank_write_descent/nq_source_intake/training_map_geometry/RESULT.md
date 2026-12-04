# Fitted odd and SiLU write maps follow nearby directions

Across the **24** fixed Natural Questions trajectories, the Frobenius norms of the additive write correction after 32 exposures range from **0.1818 to 0.2260**. The same-age odd–SiLU direction angles range from **0.46° to 6.61°** at that exposure, and range from **2.50° to 3.65°** for the paired basis alone. The directions are measured in the original ambient matrix coordinates as \(B C_t\), before native FP32 composition and BF16 weight rounding. [All 24 fits and exact seal](../TRAINING_RESULT.md) · [Exact score-free aggregate](geometry-54270015.safe.json)

| Basis construction | Final odd–SiLU angle range | Final singular-energy participation ratio |
| --- | ---: | ---: |
| Parent | 0.46°–0.55° | 1.06–1.11 |
| Paired | 2.50°–3.65° | 1.12–1.21 |
| Marginal | 2.95°–6.61° | 1.11–1.20 |
| Shuffled | 3.08°–3.82° | 1.12–1.19 |

This concentration describes how much squared singular mass is carried by the strongest directions in the accumulated matrix. The late **16→32** increments still make **24.8°–51.0°** angles with the first segment across the complete roster. The endpoint distance is **92.4%–96.6%** of the length of the five-checkpoint polyline. Similar final maps across routes coexist with movement within each route, and the measured polyline covers only the archived exposures.

For each seed and basis, the first cross-route edge arrives by the radius at which both routes become internally connected. The registered route-separation interval is empty in **all 12 graphs**. This uses exact distances between eight normalized nonzero checkpoints per graph. The three paired-basis projections retain **88.5%–95.4%** of centered Gram energy and have **6.9%–12.6%** RMS relative distance distortion. The plot illustrates those trajectories with independently oriented two-dimensional axes. The component test uses original-space distances. [Finite connectivity and perturbation bound verified in Lean](formal/VERIFICATION.md) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-trained-write-paths)

CPU job **54270015** completed in **8s**, with exact aggregate SHA-256 **effc9d5f6fa5c1fa2d2604cce78404938c9531b04e19ae89aea8d991e43958ae**. It used only the sealed basis and coefficient tapes. Development labels and outcomes, the independent 96-article role, and source records stayed closed. Behavioral performance and causal specialization require their separate comparisons. [Registered scope](PROTOCOL.md) · [Exact figure replay](plot_training_map_geometry.py)
