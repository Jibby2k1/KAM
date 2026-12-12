# How much does the control direction matter?

The radial model usually reacted more strongly when we changed one coordinate associated with spacing. **Two close calls depended on which way we pointed the random controls.** One initialization, 12007, reversed the comparison on every source with either control. No predictive gain is established.

![Paired loss slopes by initialization with two sign changes highlighted](starts.png)

We held the assignment of encodings (PCG64 seed 71429) and training order (8711) fixed, used nine new paired starts (12001–12009), trained for 512 updates and refit the direction on FineWeb-Edu for each model. These are the same previously examined texts. The measurements below are derivatives at the original prediction, averaged over both encodings. A positive slope means loss rises locally as we exchange the coordinate. We did not repeat finite KL matching on these starts.

| Source | Dot swap | Radial swap | Difference | Difference after original controls | Positive starts, balanced / original |
|---|---:|---:|---:|---:|---:|
| C4 | −.01757 | .04015 | .05772 | .05877 | 8 / 8 |
| arXiv | .00191 | .07227 | .07036 | .07573 | 8 / 7 |
| PubMed | −.00482 | .06253 | .06735 | .07577 | 8 / 7 |

The original replication required a positive average and at least eight positive starts on **each** source and their equal-weight average. It failed on arXiv and PubMed. The equal-source mean was +.07009 with the original controls and +.06514 with balanced controls, both positive in eight starts. The latter comparison is exploratory.

## Why both signs cancel

Write v for the logit derivative along a query perturbation, p for native probabilities and y for the next token. The [normalized loss slope](Fisher.lean) is (Eₚ[v] − vᵧ) / SDₚ(v) when the denominator is positive. Reversing the perturbation negates v and preserves its standard deviation. The mean over opposite signs is therefore exactly zero. We obtained the opposite sign algebraically. This measures the signed swap alone. It cannot show that the probe direction is more exceptional than random directions of comparable magnitude. Finite steps can have curvature and need not cancel.

## Correcting the history mask

For target index t, the original screen checked for a difference through t. The corrected screen requires the first differing index to be strictly less than t, plus agreement on the four preceding inputs. Two renderings first differing at t have identical model inputs through t−1. They cannot supply a nonzero swap. The original FineWeb-Edu probe fit required target equality, so its membership was unchanged.

| Source | Original | Strict | Strict with differing targets |
|---|---:|---:|---:|
| C4 | 83,674 | 83,669 | 15,243 |
| arXiv | 79,839 | 79,830 | 14,634 |
| PubMed | 72,179 | 72,177 | 14,722 |
| Total | 235,692 | 235,676 | 44,599 |

An independent first-index check across 27 original fit-by-source arrays confirmed zero displacement effect at all 16 extra positions and exact agreement between the strict mask and derivative eligibility. They also all failed the KL floor. The original matched numerator and retained count stand. The original below-floor total includes 144 extra fit-position pairs, giving 358,854 under the strict rule. Historical unfiltered estimates and coverage retain their original denominators.

The strict replay reproduced all paired model hashes at steps 0, 128 and 512. Maximum absolute change across the new starts’ aggregate derivative cells was below 6 × 10⁻¹⁷. HPG jobs 55377951 and 55377952 performed the audit and replay. Run [starts.py](starts.py) with NumPy and Matplotlib to reproduce the figure and aggregate checks from [the exported slopes](starts.json). These files do not include individual texts or weights.
