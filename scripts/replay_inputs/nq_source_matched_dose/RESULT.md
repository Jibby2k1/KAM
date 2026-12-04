# FP32 endpoint reconstruction limits the matched-dose engineering check

On the original 16 Natural Questions engineering articles, **7/16** meet the matched-dose geometry across all three fixed fits. There are **4/8** at 2K–4K and **3/8** at 4K–8K. The registered advance rule was 12 overall and at least 6 per width band. [Fixed comparison](PROTOCOL.md) · [Exact geometry receipt](capacity.safe.json)

| Fit | Feasible 2K–4K | Feasible 4K–8K | Total |
| --- | ---: | ---: | ---: |
| 731201 | 7 | 5 | 12 |
| 731211 | 7 | 4 | 11 |
| 731221 | 6 | 6 | 12 |
| Joint | 4 | 3 | 7 |

Every failed article–fit first encountered an FP32 endpoint reconstruction mismatch, in 4, 5 and 4 articles across the three fits. Across **1,536** full rays and **3,072** requested low and high dose selections, **16** rays failed the endpoint reconstruction check. All remaining selections meet their local dose and direction thresholds, with no low–high word collisions. The joint rule depends on all 32 rays in every fit. This is feasibility for the specified FP32 subtraction–multiply–addition, with the original native BF16 endpoints already verified. It gives no evidence about the score from an equal-dose intervention.

The numerical issue appears when an exact small endpoint component is lost in rounding the difference from a much larger starting component. An endpoint-preserving weighted blend is a separate registered follow-up. It retains both directions, sites, target doses, angle and error tolerance, and the three-fit intersection. [Endpoint-preserving protocol](../nq_source_matched_dose_blend/PROTOCOL.md) · [Checked nearest-dose rule](formal/VERIFICATION.md)

Array **54178465** ran three non-Bala RTX jobs in **2m27s**, **2m29s** and **2m24s**. CPU grade **54179009** completed in **8 seconds**. The aggregate SHA-256 is f52ee970e49deaa0638e98820d45c3a3ec16c1a8cd22da5975fa9a1a05104581. There were only stock captures on the engineering role. The answer head and held scoring remained closed. [Execution](EXECUTION.md)
