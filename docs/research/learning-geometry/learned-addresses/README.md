# When does a learned bend help?

A small spline head improved a frozen decoder blend relative to an equally sized additive head on Reuters and BillSum. **The spline head made worse predictions by itself.** The advantage came from how its forecasts combined with the decoder. It reversed in all four comparisons on other publishers, with three adjusted intervals excluding zero.

![Effect of replacing the additive head with a spline in an equal blend and how observed answers change between sources](partners.png)

## From counts to trainable parameters

Our [earlier test](../continuation-identity/) showed that assigning probability to specific tokens mattered. We tried teaching a small predictor to do that without storing counts at inference. The original decoder sees the passage so far. The short head sees the last two pieces. Each predicts a distribution over 2,046 tokens. We average the two distributions equally, using the decoder alone on the first prediction.

For embeddings u and v, each of width 32, the two queries are

    additive     u + v + a ⊙ (u − v)
    spline       u + v + a ⊙ |u − v|

The absolute value and multiplication act separately on each coordinate. Both queries score learned output keys by dot product plus bias. The 198,494 parameters per head include the embeddings, query coefficients, output keys and bias. The two heads start identically. In the additive version, a can be absorbed by rescaling the two embeddings. Parameter counts match but effective function classes differ.

A simple test for interaction compares the sum of two diagonal entries of a square with the other two. Every scalar function f(u)+g(v) has difference zero. At coordinates ±1 the spline gives −4a. Thus a nonzero bend can represent a genuine interaction. [Lean proof](Query.lean) · [Axiom audit](Address.log). This says nothing about how useful the learned bend will be.

## Could the head learn from a table?

We split the training windows into four folds by document, keeping repeated copies together. For each triple we looked up the two most common continuations of its prefix in the other folds. Where available, those continuations supplied a quarter of the target weight. We compared ordinary next-token training, the correct teacher and an assignment shuffled within fold and final token. The shuffle preserved the teacher's aggregate target mass within each stratum. Some teacher labels remained the same. The frozen decoder did not receive these updates.

| Forecast | Reuters perplexity ↓ | BillSum perplexity ↓ | Reuters top one | BillSum top one |
|---|---:|---:|---:|---:|
| Frozen decoder | 36.22 | 35.31 | 26.3% | 32.4% |
| Blend with observed-label spline | 36.56 | 34.99 | 27.6% | 34.4% |
| Blend with shuffled-teacher spline | 36.77 | 34.95 | 27.3% | 34.1% |
| Blend with taught additive | 35.99 | 34.28 | 27.5% | 34.2% |
| Blend with taught spline | 35.81 | 34.13 | 27.9% | 34.8% |
| Blend with two stored continuations | 25.32 | 24.03 | 35.3% | 41.2% |
| Blend with full two-token counts | 22.96 | 21.88 | 35.7% | 41.5% |

The taught spline saved 20.85 and 24.84 millinats per target over its observed-label version, and 26.54 and 23.87 over its shuffled control. Against the taught additive blend it saved 4.94 [1.47, 8.22] and 4.42 [0.35, 8.57]. Against the decoder alone it saved 11.33 [−0.41, 22.55] and 33.99 [20.73, 47.44]. **The full decision rule failed** because the Reuters interval against the decoder included zero. The table remained much stronger. Its two-entry version also uses the one-token table and backoff normalizer.

## Why could a weaker predictor make a better partner?

For losses d and h on one correct token, equal probability mixing gives

    blend loss = (d + h)/2 − log cosh((d − h)/2).

The second term measures the reduction relative to averaging losses. It is positive when the two probability forecasts for this token differ. The following analysis excludes the first target, which has no pair.

On Reuters the standalone spline cost 32.14 millinats more than the additive head. Half that penalty is 16.07. The second term increased by 21.04. The resulting saving was 4.98 before rounding. On BillSum the corresponding calculation is 26.26 − 43.63/2 ≈ 4.45. Increasing the short head's share to 75% reversed the mean advantage on both. This identity describes the result. It does not guarantee that increasing disagreement helps.

We removed the nonadditive part of the hinge using the training sample's separate token marginals. For h(u,v), we retained E[h(u,V)] + E[h(U,v)] − E[h(U,V)] under independent U,V. Removing the residual cost 7.85 and 5.00 millinats on the source panels. Against an equal-length signed coordinate permutation of the edit, only Reuters cleared the adjusted bound. Removal had little effect on the two outside publishers. A post-training edit cannot undo changes elsewhere in the fitted weights.

## Same prefixes, different answers

Matching two-token histories exactly and giving each shared history one vote still left a 13–19 millinat decline in the spline's relative performance across the four comparisons. For 78–83% of shared histories the samples had no common next token. Even reassigning pooled observations at random while keeping sample sizes fixed would yield 63–72%. To compute that expectation, count the ways to assign whole next-token categories to one side so that their counts sum to its sample size. Divide by the number of unrestricted subsets of that size. We checked this calculation against exhaustive enumeration on small examples.

These are sample overlaps. Rare labels, editorial conventions and correlated passages can all affect them. The reassignment calculation treats rows as exchangeable and is descriptive. It cannot establish that real conditional distributions have disjoint support.

## Scope and checks

Each of two [training mixtures](../training-crossover/) has 2,560 distinct windows in 4,096 slots. Each head saw the same 262,144 sampled triples per paired start over 512 updates. The teacher saw the other folds in full. We verified all cross-fold target counts, matched initial forecasts and held-window exclusions. We trained 36 heads and rechecked endpoint losses with a separate log-space implementation on 32 evenly spaced documents per source. The source evaluations use 256 held documents each, 38,400 next-token predictions per document collection and forecast, and up to 150 tokens of context. These scores differ from the earlier isolated-pair diagnostic.

We averaged losses over the two frozen decoder branches per paired start. Intervals use 20,000 paired draws of starts and evaluation groups, with 256 Reuters documents and 248 BillSum components. Primary tails adjust for 20 contrasts. Secondary tests use 149 positions per document, adjusting 18 contrasts, with 89 rOpenSci posts in 74 groups and 88 Carpentries posts in 58 groups. All collections were previously examined. Three starts and one sample per collection limit inference. No improvement in backbone pretraining or general advantage over attention is established.

[Scores](scores.csv) · [Primary tests](tests.csv) · [Interventions](rank.csv) · [Loss decomposition](parts.csv) · [Shared prefixes](overlap.csv) · [Conditional breakdown](conditional.csv) · [Reassignment check](null.csv) · [Figure code](plot.py)

In the tables wire denotes Reuters, bill denotes BillSum. D and S are additive and spline heads. O, T and X indicate ordinary, taught and shuffled targets. Solo rows use the decoder for the first target. Top two is the fraction of targets where the correct token appears in the two highest-scoring choices. Positive test differences favor the listed model.
