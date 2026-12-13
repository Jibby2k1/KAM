# Does the early order effect change the spread or the shape of head roles?

Exploratory analysis of the opened PNNL order-age study. Retain all starts and reports. Each prediction summary averages over 150 targets. For each layer-two head take the loss penalty of restricting access to three positions, sort the three penalties, and subtract their mean. Sorting removes every possible head permutation independently per report and fit. The resulting geometry concerns the shape of the response across heads, not physical head identity.

Let a,b denote the two centered, sorted vectors, with radii r,s equal to root mean square across heads. Per report the minimum squared difference after removing a common shift equals

    mean((a−b)²) = (r−s)² + 2(rs−mean(ab)).

Call the first term spread and the second shape. The second term is 2rs(1−cos θ) for nonzero radii and zero when either radius vanishes. Retain zeros and near ties. A larger spread term indicates more variation in the degree of specialization under this intervention. A larger shape term means the relative spacing between the weakest, middle and strongest penalties changed. Neither implies that one model predicts better.

For both architectures and both horizons report the cold minus warm difference of six squared changes. Use spread, shape, their difference, common shift, clean calibrated loss and clean raw loss. For the last two use the squared difference in report-average losses, not a distance between token distributions. Resample 12 starts and 1,024 reports in a paired Cartesian product, 50,000 draws with PCG64(55661), generating all starts then all reports. Adjust the 24 intervals by Bonferroni. Report percentages as ratios of pooled energies without intervals. Require positive lower endpoints for both scorers for a shared positive contrast. No transfer claim. The follow-up is post hoc.
