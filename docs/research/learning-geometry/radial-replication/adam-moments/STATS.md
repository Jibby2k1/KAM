# Which Adam moment contributes more to the continuation penalty?

Each cell has four labels p, m, v, c, in that order. The first three specify the source of model parameters, Adam's gradient mean and Adam's squared-gradient mean at update 32. The fourth specifies the loss used for updates 33–128. Use 0 or O for ordinary training and 1 or D for direct weighting. Pair all 16 cells within scorer, start (50411–50416), training order (0–3) and RFC document. Each of the 1,024 documents has 150 targets and equal weight. The endpoint is update 128.

## What is split

Let Y(p,m,v,c) be cost. Use calibrated negative log likelihood in nats per target, natural log rank and negative top-one accuracy as a fraction. Positive effects indicate increased cost. Holding p fixed, define the continuation penalty

    Dmv = Y(p,m,v,1) − Y(p,m,v,0).

These four penalties describe how the effect of direct continuation depends on the inherited optimizer state. The other moment can be held fixed at either source. The following comparisons apply separately to every paired observation.

| Label | Quantity | Interpretation |
|---|---|---|
| M0, M1 | D10 − D00, D11 − D01 | First moment contribution at fixed second moment |
| V0, V1 | D01 − D00, D11 − D10 | Second moment contribution at fixed first moment |
| M | (M0 + M1)/2 | Symmetric first moment contribution |
| V | (V0 + V1)/2 | Symmetric second moment contribution |
| A | D11 − D00 | Joint Adam contribution |
| MminusV | D10 − D01 | First minus second contribution |
| MV | D11 − D10 − D01 + D00 | Interaction between moments in the continuation penalty |

The two possible replacement orders give A = M0 + V1 = V0 + M1. Their average gives A = M + V and MminusV = M − V. MV = M1 − M0 = V1 − V0 also equals the change in the moment-by-moment interaction between the two continuation losses. Check all identities per document. Joint A uses the equal-source cells from the earlier parameter versus Adam comparison. Reusing these controls does not independently replicate that study.

## Registered contrasts

For each of M, V, A, MminusV and MV test four quantities. The labels p0 and p1 denote the two parameter sources, pooled their equal mean and change the p1 value minus p0. Also test M0, M1, V0 and V1 pooled across parameter sources. This gives 24 contrasts for each scorer and metric. Individual D values and the unpooled M0, M1, V0 and V1 are descriptive. Use raw accuracy and reciprocal rank for score tables, and exponentiate the mean NLL to obtain perplexity.

## Paired inference

Use the switch-state bootstrap with 50,000 draws. Restart PCG64(51177), draw all rows of six starts first, then four orders, then 1,024 documents per row, int64 in row-major order with replacement. Use every combination in each row with multiplicity. Share draws across every state, scorer and metric. Use linear percentile endpoints at 0.025/144 and 1−0.025/144 for a single Bonferroni family of 24 × 2 × 3 comparisons.

A positive joint decision requires positive adjusted lower endpoints for NLL and log rank, a mean NLL penalty at least 0.001 nats per target, and positive means on both metrics in every order and at least five common starts. Reverse signs and use upper endpoints for a negative result. Otherwise unresolved. Decide accuracy cost separately with a strictly signed adjusted interval, the same direction in all four orders and at least five starts. Accuracy cannot promote a failed joint decision.

**Primary decision.** The first moment contributes more to a positive penalty if pooled A, M and MminusV all pass positively. The second contributes more if pooled A and V pass positively while MminusV passes negatively. Require the same conclusion in both scorers. A difference alone does not establish that either contribution is harmful. An unresolved comparison does not imply equality.

Apply these rules separately to each p for secondary conclusions. Require both per-p gates to claim persistence across parameter sources. Use change-MminusV to test whether the relative contributions differ by parameter source. For a positive contribution under both backgrounds of the other moment, require M0 and M1 or V0 and V1, respectively, pooled over p. Use the signed MV test for a moment interaction. Require both scorers for shared secondary claims.

The RFC panel and original joint switch were opened before this follow-up. Mixed moment states may be atypical. These finite interventions measure sensitivity to inherited states under one continuation schedule. They do not show that the moments are independent mechanisms, that the effects persist beyond update 128 or that another optimizer would train better. The intervals condition on the training corpus and opened source. The 24 fits per scorer share starts and orders.

Run `python -B infer.py` and `python -B decision.py`. Both accept `--self-test` without reading results. The analysis writes scores, cells, contrasts, margins, tests and conditional CSV files.
