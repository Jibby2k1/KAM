# Correct option ranking can coexist with almost no option-token probability

On the same 864 Ohio views, untouched Llama ranks the correct space-prefixed option first on **846/864** views at an empty assistant start. It assigns those three letters mean total probability of **\(2.38\times10^{-10}\)**. Beginning the reply with the fixed **Answer:** prefix changes that probability to **0.99999925**, makes the ranking correct on **864/864**, and makes those choices appear as the native unrestricted first token on **864/864**. [Exact aggregate](readout-geometry-grade-54260122.safe.json) · [Course figure](https://www.raulv.dev/KAM/results.html#census-ohio-readout-geometry)

This diagnostic crosses the two assistant prompt states with the two different three-letter inventories. The tables, numerical options and user instructions stay the same in all four cells. Reading the other inventory from the same full-vocabulary logit vector changes only which three output rows are evaluated. Both originally scored cells replay all **5,184** archived BF16-promoted option words and **1,728** unrestricted top IDs exactly before any owner label is opened. [Fixed experiment](PROSPECT.md)

| Assistant reply starts with | Option tokens used for scoring | Strict among three | Mean inventory probability | Conditional NLL (nats) | Unrestricted exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Empty | Bare | 553/864 | 0.024879 | 0.505822 | 0/864 |
| Empty | Leading space | 846/864 | \(2.38\times10^{-10}\) | 0.164096 | 0/864 |
| **Answer:** | Bare | 864/864 | \(1.95\times10^{-11}\) | 0.00002627 | 0/864 |
| **Answer:** | Leading space | 864/864 | 0.99999925 | 0.00000230 | 864/864 |

At fixed space-prefixed inventory, the prefill improves conditional gold log probability by **+0.16409 [0.13848, 0.19650] nats**. It increases all-36 strict county success from **22/24** to **24/24**, with a descriptive paired interval from **0** to **5/24** for the difference. Intervals resample whole counties within printed target position. Mean log probability on the space-prefixed inventory rises from **−22.56159** to approximately **−0.00000075 nats**. In the bare inventory, the prefill still improves conditional ranking and shifts almost all probability away from that inventory. These measurements distinguish confidence conditional on three tokens from the chance of emitting any of them.

The **+22.72568**-nat unconditional improvement at fixed space-prefixed inventory decomposes into **+22.56159** from inventory log probability and **+0.16409** from conditional gold preference. The same prefix edit at fixed bare inventory gives an unconditional change of **−20.77031** nats, combining **−21.27611** from inventory log probability and **+0.50580** from conditional gold preference.

## Why a small direction cosine can still move the answer

For a fixed gold and foil pair, its linear head margin changes by \((w_{\rm gold}-w_{\rm foil})^\top(h_1-h_0)\). The prefix moves the final readout state by average L2 norm **190.23**. The mean cosine between this movement and the oriented gold-minus-foil head row is **0.0487** for bare tokens and **0.0625** for space-prefixed tokens. The displacement and the row norms yield mean gains of **+7.397** and **+10.305** logit units, respectively. The mean absolute difference between this projection and the represented native change is **0.0388** and **0.0635**. Each result pairs both foil margins for all 864 views.

At the earlier, shared last position of the unextended prompt, the two native forwards reproduce exactly in **72/864** views. The average shared-position L2 difference is **3.178**, separate from the average **190.23** between the two actual prediction positions. The measured BF16 path varies with the extended prompt shape at the common position. This observational geometry does not locate which layers shift the preferred option. The same Ohio developmental cohort is used throughout. No Texas scores or role enter this analysis.

## Execution

Native comparison **54257358** completed in 57 seconds on one Joel Harley RTX PRO 6000. Its blind receipt digest is **7d91719cb6ccd919722a3d80a4f50683ef17237d24eaa82ad7bf05a9f6f88f22**. Independent CPU grade **54260122** completed in 5 seconds, with digest **789ecc4065f0a615cbe9691ae54011dd04c07b41e5ce06145ff543d95fce7f7c**. The worker and grade reuse the approved native model and verified previous scope. All individual tapes remain in owner custody. [Runbook](RUNBOOK.md)

    python -BWerror plot_readout.py readout-geometry-grade-54260122.safe.json census-ohio-readout-geometry
