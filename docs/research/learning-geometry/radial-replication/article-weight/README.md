# Can an article teach the decoder how to mix?

Earlier tokens carried information about how to combine the two predictors. Using the article’s own history beat borrowing a different article’s history in all 20 comparisons. Against a fixed 50/50 blend, the adaptive rule won four, lost twelve and was inconclusive in four. No decoder passed the full selection rule. These five previously scored sources support article-specific adaptation as a mechanism. They do not establish a general improvement in perplexity.

![Average decoder weight and cumulative savings](posterior.png)

## The early lead on Reuters disappeared

In the full dot model, the mean decoder share rose from 50% to 74.6% before target 32. Cumulative savings against an equal blend peaked at 1.41 nats per article after 38 targets and ended at −0.74 after 150. Full radial peaked at the same position and ended at −0.72. These peaks were located after inspecting the trajectories. They are descriptive. The curves alone cannot distinguish a change in article content from a position effect or slow adaptation.

For the full dot model, even knowing the best fixed share for each Reuters article in hindsight could save only 6.65 millinats per target over an equal blend. Learning the share online cost 11.57 relative to that oracle. The result was a net loss of 4.91 millinats per target. On reviews the opportunity was 21.33 and the cost was 11.48, giving a net saving of 9.85. Yet a single development-calibrated share on reviews still achieved 119.62 perplexity against 120.47 for online updating.

The history control answers a different question. Swapping in another article’s weights increased loss by 3.81 millinats per target on Reuters with full dot attention, with an adjusted interval of 1.87 to 5.89. A weight can be better matched to the article than an arbitrary alternative while remaining worse than a fixed reference. No neural parameters changed during this adaptation.

| Adaptive rule against | Wins | Losses | Inconclusive |
|---|---:|---:|---:|
| Different article | 20 | 0 | 0 |
| Equal blend | 4 | 12 | 4 |
| Refit constant | 7 | 8 | 5 |
| Original constant | 4 | 14 | 2 |

Losses apply the win rule in reverse for description. The 20 comparisons per reference cross five sources, two attention scores and two window conditions. They share data and are not 20 independent replications.

## Prediction quality and cost

The six prediction columns show perplexity. Lower is better. The last three columns show millinats per target relative to an equal blend. Net equals opportunity minus cost before rounding.

| Source | Model | Window | Adaptive | Sham | Half | Refit | Original | Oracle | Opportunity | Cost | Net |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wire | dot | full | 96.29 | 96.65 | 95.82 | 99.57 | 98.03 | 95.18 | 6.65 | 11.57 | -4.91 |
| reviews | dot | full | 120.47 | 120.80 | 121.67 | 119.62 | 119.61 | 119.10 | 21.33 | 11.48 | 9.85 |
| xsum | dot | full | 98.28 | 98.78 | 99.42 | 97.75 | 97.76 | 97.17 | 22.91 | 11.45 | 11.46 |
| arxiv | dot | full | 109.64 | 110.07 | 109.14 | 110.20 | 109.46 | 108.44 | 6.43 | 11.02 | -4.59 |
| c4 | dot | full | 155.07 | 156.52 | 155.26 | 155.42 | 154.61 | 153.29 | 12.79 | 11.57 | 1.21 |
| wire | dot | local | 96.91 | 97.15 | 96.56 | 99.33 | 98.13 | 95.81 | 7.84 | 11.38 | -3.54 |
| reviews | dot | local | 116.13 | 116.37 | 115.64 | 115.63 | 115.31 | 114.85 | 6.85 | 11.03 | -4.17 |
| xsum | dot | local | 96.15 | 96.45 | 96.21 | 95.64 | 95.55 | 95.09 | 11.74 | 11.08 | 0.66 |
| arxiv | dot | local | 111.20 | 111.55 | 110.70 | 111.04 | 110.64 | 110.00 | 6.37 | 10.81 | -4.44 |
| c4 | dot | local | 152.78 | 153.76 | 152.25 | 152.79 | 152.14 | 151.06 | 7.85 | 11.36 | -3.51 |
| wire | radial | full | 95.85 | 96.22 | 95.39 | 98.89 | 97.45 | 94.74 | 6.75 | 11.57 | -4.82 |
| reviews | radial | full | 119.72 | 120.04 | 120.63 | 118.88 | 118.85 | 118.36 | 19.07 | 11.45 | 7.62 |
| xsum | radial | full | 97.65 | 98.08 | 98.52 | 97.11 | 97.10 | 96.54 | 20.23 | 11.39 | 8.84 |
| arxiv | radial | full | 109.67 | 110.11 | 109.19 | 110.03 | 109.39 | 108.46 | 6.66 | 11.02 | -4.36 |
| c4 | radial | full | 154.58 | 155.96 | 154.66 | 154.82 | 154.08 | 152.81 | 12.01 | 11.55 | 0.47 |
| wire | radial | local | 97.01 | 97.27 | 96.63 | 99.20 | 98.07 | 95.91 | 7.47 | 11.39 | -3.92 |
| reviews | radial | local | 115.96 | 116.20 | 115.47 | 115.43 | 115.14 | 114.69 | 6.79 | 11.04 | -4.24 |
| xsum | radial | local | 95.90 | 96.20 | 95.92 | 95.38 | 95.30 | 94.84 | 11.32 | 11.08 | 0.24 |
| arxiv | radial | local | 110.38 | 110.71 | 109.82 | 110.27 | 109.85 | 109.20 | 5.68 | 10.82 | -5.13 |
| c4 | radial | local | 152.46 | 153.42 | 151.91 | 152.41 | 151.79 | 150.74 | 7.73 | 11.37 | -3.64 |

## Average decoder share before each target

| Source | Model | Window | 1 | 16 | 32 | 64 | 128 | 150 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wire | dot | full | 50.0% | 72.0% | 74.6% | 65.1% | 55.9% | 54.7% |
| reviews | dot | full | 50.0% | 32.0% | 30.9% | 31.9% | 33.0% | 33.2% |
| xsum | dot | full | 50.0% | 29.2% | 29.5% | 30.6% | 32.4% | 32.9% |
| arxiv | dot | full | 50.0% | 41.9% | 42.4% | 43.2% | 44.4% | 44.6% |
| c4 | dot | full | 50.0% | 34.4% | 35.9% | 37.9% | 40.1% | 40.4% |
| wire | dot | local | 50.0% | 68.4% | 66.3% | 62.0% | 58.0% | 57.3% |
| reviews | dot | local | 50.0% | 39.7% | 40.1% | 41.0% | 42.0% | 42.1% |
| xsum | dot | local | 50.0% | 37.6% | 38.8% | 38.5% | 38.6% | 38.7% |
| arxiv | dot | local | 50.0% | 43.3% | 43.8% | 43.7% | 44.1% | 44.2% |
| c4 | dot | local | 50.0% | 40.3% | 41.8% | 43.1% | 44.1% | 44.2% |
| wire | radial | full | 50.0% | 71.5% | 74.3% | 64.9% | 56.2% | 55.0% |
| reviews | radial | full | 50.0% | 32.3% | 31.5% | 32.7% | 34.0% | 34.3% |
| xsum | radial | full | 50.0% | 29.7% | 30.5% | 31.7% | 33.6% | 34.1% |
| arxiv | radial | full | 50.0% | 41.8% | 42.2% | 43.0% | 44.1% | 44.3% |
| c4 | radial | full | 50.0% | 34.7% | 36.3% | 38.3% | 40.6% | 40.9% |
| wire | radial | local | 50.0% | 67.7% | 65.2% | 61.2% | 57.5% | 56.8% |
| reviews | radial | local | 50.0% | 39.7% | 40.3% | 41.2% | 42.1% | 42.2% |
| xsum | radial | local | 50.0% | 38.0% | 39.1% | 38.8% | 38.9% | 39.0% |
| arxiv | radial | local | 50.0% | 43.8% | 44.4% | 44.5% | 45.1% | 45.2% |
| c4 | radial | local | 50.0% | 40.5% | 41.9% | 43.2% | 44.2% | 44.3% |

## How to read the comparison

Every article starts with the same eleven candidates. Candidate j gives the decoder a share of j/10 and gives the remaining share to the stronger count table. We multiply its current probability by the likelihood of each observed token, then normalize. The next prediction uses the average share under those updated probabilities. This changes one number without changing decoder parameters.

For a simple example, suppose the count table gave the first observed word 20% probability and the decoder gave it 60%. The eleven likelihoods range from 0.2 to 0.6. Their sum is 4.4. The all-decoder candidate therefore receives 0.6/4.4 of the next vote. Averaging all eleven shares with these new weights changes the decoder share from 50% to 60%. The interactive course example repeats this for ten observations.

The **sham** takes the same-position share from a different article in the block, with a one-row cyclic shift. It retains the average share and its distribution. It tests whether the article's own history matters beyond the typical trajectory for its source. It is a diagnostic, since another article's stream may be unavailable. The **half** reference splits the vote evenly. **Refit** and **original** use constant shares calibrated separately for each fit on 1,024 development documents using stronger or original smoothing, respectively. All comparisons here evaluate the stronger table.

## A guarantee with a cost

Write Z(t) for the sum of the eleven candidate likelihoods of the first t observed targets. Z(0) is 11. The probability of the next realized target under the updated mixture equals Z(t+1)/Z(t). Multiplying over the article cancels the intermediate sums.

    adaptive loss = log(11) − log Z(150)
    oracle loss  = −log(maximum candidate likelihood)
    0 ≤ adaptive loss − oracle loss ≤ log(11)

The oracle uses all 150 answers to choose a single fixed share for that article. It cannot be deployed. The bound is approximately 0.01599 nats per target, resetting for each article. It gives no guarantee against an expert switching shares or a continuous optimum. The [Lean proof](Evidence.lean) verifies normalization, the evidence identity and the finite expert bound for positive likelihoods with [standard axioms](evidence.log). Numerical tests compare log-domain predictions with direct sequential updates and check the identity and bound for every row.

The best possible saving over an equal blend within this grid is the equal loss minus the oracle loss. Subtracting the cost of identifying the share gives the realized saving. Because the grid includes 50%, this opportunity cannot be negative. A favorable opportunity alone does not establish that a short prefix can identify a good share.

## Experimental scope

The five sources were opened previously. Reuters and movie reviews each contribute 1,024 articles. XSum, arXiv and C4 each contribute 1,536. Each article supplies one prefix with 150 next-token targets. A deterministic reset prevents cross-article memory. Source overlap and selection limits from the prior studies still apply.

We replayed nine paired initializations of two attention geometries and two window conditions. Dot uses scaled inner products. Radial adds a key norm penalty. Full attention reaches all earlier positions within the window. Local attention retrains each of two layers with a three-position attention mask. Stacking and input mixing extend its effective reach. We compare weighting rules within each fitted decoder. The study does not test architecture superiority or new-source transfer.

Intervals use 100,000 crossed draws over initialization and article blocks of 32, pairing methods and keeping each sham cycle intact. We used two-sided Bonferroni limits for a nominal 95% family of 80 tests. A win requires a positive lower bound and at least eight favorable starts. The nomination rule requires all four wins on all five panels for a model and window condition. Related articles may remain dependent. The [protocol](PLAN.md) describes the rules. Aggregate outputs omit private token arrays and original receipts needed for a replay.

[Scores and opportunity](scores.csv) · [Adjusted tests](tests.csv) · [All 150 positions](paths.csv) · [Verification](independent.log)
