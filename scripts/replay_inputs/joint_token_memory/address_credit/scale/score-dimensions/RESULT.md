# Preserving scores, addresses, and useful values are separate tests

Approximating the query–key score directly preserves substantially more distant shortlist slots than keeping the directions with the largest key variance. At rank eight, slot retention improves by **22.51** and **20.41 percentage points** at decoder widths 192 and 288. The correct-token gains over key PCA are just **+0.13** and **+0.83 points**. Neither width meets the predeclared two-point recovery criterion. Both decoders use 48-dimensional retrieval features.

## The same final checkpoints, same ranks and same candidates

| Width | Rank-eight method | Relative squared score error | Original distant slots retained | Eligible distant targets recovered |
| --- | --- | ---: | ---: | ---: |
| 192 | Score-moment factors | 1.22% | 53.93% | 21.81% |
| 192 | Key PCA | 80.19% | 31.42% | 21.68% |
| 192 | Random subspace | 72.34% | 10.85% | 17.59% |
| 288 | Score-moment factors | 1.28% | 53.56% | 22.68% |
| 288 | Key PCA | 82.70% | 33.15% | 21.85% |
| 288 | Random subspace | 84.64% | 9.61% | 15.59% |

Relative score error is the sum of squared errors divided by the squared energy of the full causal score matrix in that age band. Full-rank distant recovery is **22.85% and 23.26%**. The rank-eight paired host-and-seed intervals for slot gains are **[19.37, 25.57]** and **[17.85, 22.70]** points. For recovery they are **[−1.26, 1.54]** and **[−0.42, 2.13]**. Different addresses can show the same token, so improving exact slot retention does not guarantee an additional recovery. The registered primary decision required both improvements. The near-band and all ordinary-dot and shifted-label comparisons are in the aggregate.

## How scores can look close while selections change

The score-based factors minimize independent-pair squared error using the uncentered query and key moments from 64 disjoint validation hosts. For positive-definite moments \(Q,K\), rank-\(r\) factors are obtained by truncating the SVD of \(Q^{1/2}K^{1/2}\), then mapping back through the inverse roots. Evaluation uses the original causal candidate pairings, with the same near and far eligibility and quotas. Key PCA instead fits a centered key covariance basis on validation. In the final correct-label fits, eight PCA dimensions account for **65.9–69.6%** of distant-key variance across widths and seeds. Eight score-moment factors account for **98.8–99.2%** of the corresponding independent squared-score spectral mass. None of the final correct-label moments required eigenvalue flooring. The two percentages describe different objectives.

Identical query and key marginals can generate different pairings. A rank-one optimum over all independent pairs can miss one of two naturally paired scores that another rank-one map matches exactly. [Worked two-dimensional example](PAIRING_NOTE.md) · [Lean proof and axiom audit](IndependentScoreMoments.lean)

Selecting a list is a second test. If two scores differ by \(d\), reaching a tie costs at least \(d^2/2\) in squared changes to those two scores. Near ties can therefore move even when average error is low. Common shifts of a query's scores also leave ordering unchanged, while this raw squared-error metric counts them. The experiment establishes the measured gap between score fit and selection, leaving the contribution of such common shifts to be quantified separately. [Sharp score-gap result](IndependentScoreMoments.lean) · [Axiom audit](IndependentScoreMoments.audit)

The replay fits no language model. It uses the same **64 test hosts**, **8,192 query positions**, and **3,386 eligible distant targets per seed** across all arms, and compares four fixed checkpoints through 12.58M targets. Candidate ranks are replayed with CPU BF16 model features and FP64 cosine products. This comparison makes no downstream likelihood or speed claim. [Aggregate results by age, width, rank and candidate band](summary.json) · [Measured course figure](https://www.raulv.dev/KAM/research-archive.html#capacity-score-dimensions)
