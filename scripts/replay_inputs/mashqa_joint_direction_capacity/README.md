# One shared residual can express all frozen held evidence directions

The earlier shared model learned from 235 independent fit pairs and gave 404 of the 772 target pairs the right direction. An exact local separator exists on all 772. This test uses the target labels to ask whether the **same shared** bilinear residual can realize all of their directions simultaneously in the frozen E5 representation. [Original held study](../mashqa_native_direction_capacity/README.md)

For each source pair, the two exclusive sets require their scores under the query difference to lie on opposite sides of a scalar threshold. The same matrix (I+W) scores every pair. One inequality per exclusive key gives 5,840 constraints. A fixed Gram-based proposal gives one numerical matrix. The verifier quantizes the residual and checks the strict gaps as exact integers on the stored dyadic feature coordinates. [Finite threshold equivalence and Gram proof](../retrieval_joint_threshold_gram_lean/README.md)

| Candidate built with all target labels | Exact positive directions | Minimum unscaled gap |
| --- | ---: | ---: |
| Full shared residual | **772 / 772** | +0.959653 |
| Rank at most 64 | **772 / 772** | +0.515259 |
| Rank at most 16 | **601 / 772** | −1.104795 |

The rank-64 witness is a product of independently quantized factors, so its stated residual rank is an exact upper bound. The rank-16 truncation provides a constructive positive count. A different rank-16 construction remains possible. The numerical proposal hit its fixed iteration cap and some proposed unit-side-margin constraints missed. The independent verifier certifies strict separation, which is the measured capacity claim.

This establishes joint expressibility of the paired directions on these fixed features. The target labels entered construction and each score uses both query rows in the offline direction check. The learned held comparison, ordinary single-query reversal and downstream value delivery retain separate outcomes.

![The separately fitted full and rank-16 scorers each recover 404 directions. With the target labels, the full and rank-64 witnesses certify 772 each and the rank-16 witness certifies 601.](../../../docs/demo/media/mashqa-shared-direction-capacity.png)

[Exact aggregate and solver status](receipts/capacity.safe.json) · [Source archive](E501_SOURCE.tar.gz) · [Figure source](plot_capacity.py)
