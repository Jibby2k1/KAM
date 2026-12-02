# Pair-graph coverage improves held ranking in the generated control

A rank-three score recovered 98.02% of unseen cross-type pairs when fitting saw all four query–key type blocks. It recovered exactly 50.00% averaged over the two indistinguishable teacher gauges when fitting saw the two diagonal blocks. The paired increase was 48.02 percentage points, with conditional 95% interval [47.19, 48.75] and a positive effect in all five seeds. Whole-query completeness was 88.75% with full coverage and 9.48% with diagonal-only coverage. The preregistered primary gate passed. One deterministic CPU thread ran all 20 conditions in 8.40 seconds using Torch 2.10.0 and NumPy 2.4.6.

| Score | Cross-type held pairs, covered | Cross-type held pairs, blocked | Within-type held pairs, covered | Within-type held pairs, blocked |
| --- | ---: | ---: | ---: | ---: |
| Fitted rank three | 98.02% | 50.00% | 97.07% | 97.95% |
| Full ridge | 93.75% | 49.11% | 92.78% | 95.59% |
| Rank-three SVD of full ridge | 95.66% | 36.04% | 94.31% | 85.38% |
| Key only | 51.15% | 50.00% | 52.74% | 53.78% |
| Raw dot | 0.00% | 0.00% | 48.40% | 48.40% |
| Exact known-teacher oracle | 100.00% | 100.00% | 100.00% | 100.00% |

A held pair counts only when both candidate orders are correct. All cross-type raw dot scores tie because the two types occupy disjoint coordinate blocks. The query-only predictor also ties and the fixed-slot predictor gets one of every two mirrored row views. Their strict both-order scores are zero. Cross-type learned rank-three NLL was 0.05625 nats with coverage and 11.16000 nats when blocked. The blocked factorization produced confident scores whose signs could not resolve the true gauge.

The covered factorization was correct on 79.11% of 316 gauge-paired cross comparisons with absolute teacher margin under 0.10, 93.86% of 684 with margin 0.10 to 0.30, 99.52% of 1,252 with margin 0.30 to 0.70, and 100% of 3,508 with margin at least 0.70. The blocked factorization averaged exactly 50% in every bin. These bins were fixed before fitting.

## What the exact design establishes

Both regimes used 1,152 candidate pairs and identical marginal exposures. Every query and every key had 24 atoms per fit. Common validation and evaluation edges were disjoint from both fit sets. Every full covered fit design had integer rank 144, and every blocked fit design had rank 72. Every individual held type block had rank 36. Cross-type held pair features had relative projection residual 1 under the blocked fit span and below 10⁻¹⁰ under the covered span. These row-space results address exact scalar score observability. The supervised fit used binary signs.

In each seed, the actual cross-type observations had 1,152 unique mirrored feature rows with no contradictory feature classes. Exact teacher ranking using only the displayed coordinates was possible. Yet a rank-preserving sign change left all blocked scalar training differences, labels and diagonal validation observations identical while reversing every cross-type held target. The deterministic blocked fit replay produced identical coefficients and held scores in both states. A separate duplicated-feature fixture paired every visible observation with an opposite label and lowered its within-map deterministic ceiling to one half. The two mechanisms are distinct.

## Numerical scope

The exact blocked full-Frobenius-ridge solution has zero coefficients off the observed diagonal blocks. The independent audit found fitted full-model cross margins up to 4.984 × 10⁻⁶ and post-fit SVD cross margins up to 4.528 × 10⁻⁶. Some residues exceed the original 10⁻⁹ tie threshold. These two baseline strict sign percentages are therefore sensitive to numerical residue and should be read alongside their near-exact log(2) cross NLL of 0.693147. The raw full solver gradient norms stayed below 3.51 × 10⁻⁹ across the fixed grid. The original scores, fits and threshold are preserved. The independent oracle matched direct binary64 teacher scores to integer results on all 23,040 mirrored views. Both gauge worlds retained exact teacher rank three.

The five-seed and query-bootstrap interval conditions on each generated key codebook. The protocol compares equal exposure, while the full and factored solvers have different regularizers and fitting paths. This result establishes neither a generic low-rank advantage nor retrieval quality on native text.

## Exact receipts

- Five-seed aggregate `cpu-full-v1/aggregate.safe.json` SHA-256 `a3033e477e2c63164cd2b8a4b521769565e09c1a1fcfb7eff42bfcabf5bcc644`.
- Before-held development seal `cpu-full-v1/fit-release.json` SHA-256 `0f3b88c9180c2ce22cdc0617bd4b499488ab279231c2ad9b19b8e436fa965a87`.
- Independent audit `INDEPENDENT_AUDIT.safe.json` SHA-256 `640bf5eb42b474e899f6df2d9d9e0fd2806ac30661066c5c06932d03af8a1428`.
- Toy aggregate `toy-v1/aggregate.safe.json` SHA-256 `40f34d00a7f901317649650813cd350dcbcbfb427834cdac29db56f6d8dfc4ff`. It used a different seed and smaller exact geometry, so it supplies a software check.


## Independent HiPerGator replay

UF DSI CPU job **53849149** and Joel RTX PRO 6000 job **53849150** both pass the frozen primary gate. The rank-three strict recovery, complete-query scores, five paired effects and interval agree exactly on both devices and with the local reference. Both no-refit audits repeat all **23,040** exact teacher comparisons and confirm blocked coefficient parity. The measured primary effect has **0.00-point** drift. The displayed binary64 teacher agrees with exact integer orientation on the registered panel. NumPy and Torch versions differ from the local reference.

The full generated applications take **26.37 s** on HPG CPU and **17.29 s** on RTX, excluding the independent post-fit audit. These are portability diagnostics from one run on each environment. The fit input and original 10⁻⁹ strict threshold stay in place, including numerical near-tie variation in the secondary full and SVD baselines. [CPU aggregate](hpg-results/cpu-v1/aggregate.safe.json) · [CPU audit](hpg-results/cpu-v1/audit.safe.json) · [RTX aggregate](hpg-results/cuda-v1/aggregate.safe.json) · [RTX audit](hpg-results/cuda-v1/audit.safe.json)
