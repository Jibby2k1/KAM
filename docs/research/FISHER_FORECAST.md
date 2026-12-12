# Better imitation can make a worse prediction

[Finite change theorem](CUE_FINITE_FISHER.md) · [Study aggregates](FINITE.json) · [Sensitivity checks](SHIFT.json) · [Plot code](plot_finite.py) · [Vector figure](finite.pdf)

On the Web panel, weighting by Fisher information **improved agreement with the reference by 1.337 millinats per token and worsened prediction of actual words by 2.028**. Those statements are compatible. The model and the observed words put different weights on the same changes in probability.

![Paired estimates for two goals. Forward Fisher weighting improves reference agreement on all three panels. Word loss increases on Web and is inconclusive on APNIC and DataCite.](finite.png)

## Which changes should matter more?

The [gate transfer study](GATE_TRANSPORT.md) fitted a linear map of new features to old scores on paired prefixes. Ordinary least squares treats a unit of score error equally everywhere. Intuitively, an error matters less when the decoder and memory agree.

On each prefix, keep the destination decoder probabilities $p$, memory probabilities $c$ and offset fixed. Run the source gate on the source features and add its clipped residual to the destination offset to obtain the reference logit. Write $g$ for its sigmoid. This defines a paired reference forecast $q=(1-g)p+gc$. The reference needs access to the previous model. For an alternative copy share $h$, the same destination components give $u=(1-h)p+hc$.

Let $V=g(1-g)$ and $r_i=gc_i/q_i$. The observable logit Fisher information is $F=\sum_i q_i(r_i-g)^2$. It measures how much a word drawn from this forecast tells us about the gate. For any finite change in share,

$$
\chi^2(u\Vert q)=\left(\frac{h-g}{V}\right)^2 F.
$$

This identity is exact because $u-q=(h-g)(c-p)$. The [proof](CUE_FINITE_FISHER.md) also bounds $D(u\Vert q)$ above and below using half this value when every relative probability change is smaller than one. The two-sided condition held on 86.7%, 86.1% and 85.6% of the forward Fisher rows on Web, APNIC and DataCite. We evaluated both KL directions directly on the full laws. The finite Pearson identity agreed to within $5\times10^{-15}$ across both directions and all controls.

For small final-logit changes $\delta$, $h-g$ is approximately $V\delta$. This motivates weighting squared errors in the gate score by $F$. The regression targets are **unclipped** residuals, so this remains a surrogate. Source residuals stayed inside the clipping range. All readouts use the original clipping rule when making predictions.

## Controls and decisions

The same paired 109,449 training prefixes determine each map without new labels. We also tried weighting by the uncertainty of the latent choice $V$, by Fisher information in the binary event of memory membership, and by a permutation of $F$ across training rows. If the native probability of membership is $b$, the reference mass is $m=(1-g)b+g$ and the binary weight is $g^2(1-m)/m$. All readouts have an intercept and use minimum-norm least squares. The original unweighted scores agree with the earlier transfer study.

Positive savings below favor Fisher. Reference savings compare $D(q\Vert u)$ between methods. Word savings compare log loss on actual targets. Each gain is in millinats per total prediction. The same paired prefixes, components and target words enter both comparisons.

| Forward change, 0 → 128 steps | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Reference KL saved vs unweighted | +1.337 [1.017, 1.690] | +1.748 [1.400, 2.163] | +2.118 [1.701, 2.584] |
| Word loss saved vs unweighted | −2.028 [−2.860, −1.191] | +0.462 [−0.368, 1.268] | +1.831 [−0.694, 5.779] |
| Word loss saved vs latent weighting | −0.666 | +0.042 | +0.483 |
| Word loss saved vs membership weighting | +0.760 | +0.117 | +0.100 |
| Word loss saved vs shuffled weights | −2.012 | +0.394 | +1.658 |
| Word loss saved vs supervised refit | −3.445 | −0.614 | +0.573 |

**Reference fidelity passed.** Every seed improved on all three panels, and every paired lower endpoint exceeded zero. **Predictive improvement failed.** The rule required at least +0.1 on each seed and a positive lower endpoint against ordinary, shuffled and latent weighting on each panel. Fisher also missed the separate one-millinat rule for replacing a refit. Mapping backward from the final model to the starting model improved both scores relative to ordinary mapping on all three panels. This direction uses later information.

## An exact explanation of the sign reversal

Call the unweighted and Fisher forecasts $A$ and $B$. For each prefix let $P$ assign all mass to its observed word. Score improvement is the average of $s_i=\log(B_i/A_i)$ under the chosen law. First take the sum at each prefix, then average over prefixes and seeds.

$$
\mathbb E_P s =
\underbrace{D(q\Vert A)-D(q\Vert B)}_{\text{agreement with the reference}}
+\underbrace{\sum_i(P_i-q_i)s_i}_{\text{change from scoring actual words}}.
$$

The last term on Web was −3.365 [−4.339, −2.429] millinats. It outweighed the +1.337 agreement gain. Along a hypothetical evaluation law $(1-t)q+tP$, the mean gain crosses zero at $t\approx0.397$. That fraction describes a mathematical interpolation. It estimates neither label noise nor an optimal training weight.

[How far must the evaluation law move to reverse the ranking?](CUE_LAW_SHIFT.md) If the reference mean score difference is positive and the variance is nonzero, the squared mean divided by the variance lower-bounds the Pearson divergence required to erase that lead. The proof constructs an attaining law when its probabilities remain nonnegative. This is a finite-law result. Estimating a population next-token law from a single label at each prefix is outside its scope.

**What changed in the actual predictions?** On Web the mean copy share rose from 13.95% to 15.22%. Fisher saved 9.319 per memory hit and lost 29.474 per miss. Holding these two averages fixed, break-even requires a 75.98% hit rate. The observed rate was 70.75%. On APNIC and DataCite, the corresponding break-even rates were 68.99% and 66.75%. Standardizing all three to 70% hits leaves −2.319, +0.388 and +1.279. The differing point estimates therefore involve within-group effects as well as hit frequencies.

These last checks are retrospective. [Sensitivity data](SHIFT.json) give the point estimate and two ordinary 95% endpoints for each triple. The generalization unit is a host or publication date on these **previously examined panels**. We used 24,000 paired draws with PCG64 seed 731956, conditioning on the three seeds. Shuffling used seed 731955. The results bear on preserving the behavior of a memory gate. They leave open the effect of an information-aware optimizer on ordinary pretraining.
