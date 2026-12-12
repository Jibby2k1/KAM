# Check the bounds on a fixed blend

[Analytical derivation](../CUE_OPTIMUM.md) · [Lean ingredients](../CUE_MIDPOINT.md) · [Empirical result](../GATE_CUES.md)

From this directory with Python 3.12, run

```sh
python3 -B refinement.py
python3 -B stress_refinement.py
```

Both scripts use the standard library. Leave assertions enabled. [MIDPOINT.json](MIDPOINT.json) contains group-level bootstrap summaries aggregated over the held study. The four inputs are the initial and final slopes, full gain and midpoint bonus. The first script reads them in millinats, converts to nats and reproduces [REFINEMENT.json](REFINEMENT.json). The figure independently computes its bounds from [CUE_HELD_RESULTS.json](../CUE_HELD_RESULTS.json). Recomputing the original paired bootstrap requires private grouped records.

The derivative method uses the slope certificate. An auxiliary series check uses the looser slope radius $4(U-J)$ and second-moment bound $2J$. Indeed the power series of $2r-3\operatorname{atanh}(r)+r/(1-r^2)$ starts at degree five with coefficients between zero and one. Its absolute value is bounded by $r^4/(1-r^2)$. The average of this last expression is at most $4(U-J)$ by the lower bound on the second moment.

[STRESS.json](STRESS.json) records 8,854 artificial panels of one to four rows with 64-digit decimal arithmetic. Four are degenerate. The derivative method's sufficient conditions trigger on 122 panels and the series check on 101. Every bracket produced contains the directly computed solution and extra gain on its artificial panel. Other panels test the underlying inequalities. The code never searches for a best weight on the held text.
