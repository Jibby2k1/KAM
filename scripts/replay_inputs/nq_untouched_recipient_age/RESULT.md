# Changing the learned donor direction scarcely changes evidence specificity

The same frozen Llama reader responded to a native residual edit of the same size, while the earlier and later adapter directions gave similar evidence specificity. Across **15 physically admitted Natural Questions development articles** and all three fixed fits, the direction effect was **+0.00101 [−0.00406, +0.00607]** nats per answer token and the size effect was **+0.00245 [−0.00261, +0.00752]**. Both residual controls passed. All four prespecified adapter contrasts lie within the study's practical equivalence band of ±0.05. Neither direction nor size met the rule for nominating a fresh trial. [Registered protocol](PROTOCOL.md) · [Exact released aggregate](recipient-age-54234316.safe.json)

![Fixed-reader controls and factorial effects](../../../docs/demo/media/nq-untouched-recipient-age.png)

## Same receiver, two directions and two sizes

For each article, fit, and query map, the experiment transferred a signed learned donor difference at the same block-16 source positions in one untouched pretrained recipient. Donor directions came from updates 64 and 256. Each direction was issued at both shared physical sizes, for both real evidence and an editorial control. Specificity subtracts editorial transport from witness transport. Each begins with an oriented mean of the acquisition and loss host changes.

The outcome-free admission accepted **7 of 8 shorter articles** and **8 of 8 longer articles**. One article failed the bound on attainable magnitude, common-size matching, and age-angle closure in one fit. All reported scores use the same admitted subset across maps and fits. The registered analysis gives both context bands equal weight and resamples whole articles within band, keeping fits, query maps, directions and host worlds paired.

| Adapter effect | Mean, nats per answer token | Paired simultaneous 95% interval |
| --- | ---: | ---: |
| Change from the earlier to the later direction, averaged over sizes | +0.00101 | [−0.00406, +0.00607] |
| Change from the smaller to the larger size, averaged over directions | +0.00245 | [−0.00261, +0.00752] |
| Direction effect minus size effect | −0.00145 | [−0.00651, +0.00362] |
| Specificity of the later direction at the larger size | +0.00052 | [−0.00455, +0.00559] |

| Native residual control | Mean specificity, nats per answer token | Paired pointwise 95% interval | Registered check |
| --- | ---: | ---: | --- |
| Full native edit | +0.89918 | [+0.62563, +1.16481] | Passed +0.10 floor and positive lower endpoint |
| Native edit at the adapter's larger matched size | +0.03206 | [+0.01595, +0.05213] | Passed +0.01 floor and positive lower endpoint |

At the larger size and later checkpoint, adapter swaps increased witness transport by **+0.01062 [0.00372, 0.01841]** and editorial transport by **+0.01010 [0.00192, 0.01889]** in descriptive pointwise intervals. Their paired specificity is near zero. The direction and size estimates each have mixed signs across fits and maps. Observed directional rotation can therefore coexist with very little change in witness-specific behavior at these finite doses. The result applies to the original engineering articles, measured doses, common recipient and designated cut. Transfer to new articles, causal training comparisons, and other receiver layers require separate evidence. [Earlier passive direction measurements](../nq_cross_checkpoint_geometry/RESULT.md)

## Reproduction receipts

The original outcome-free seal was **54230979**. The scoring array **54233244** finished on three non-Bala Joel Harley RTX PRO 6000 GPUs. The physical replay accepted the exact normalized JSON, donor and issued BF16 commitments. The initial score array stopped before scoring because checkpoint keys sorted differently before and after JSON decoding. The registered correction preserved every physical comparison and the original seal. Independent CPU grade **54234316** checked stock and full-residual answer likelihoods bit for bit across all three fits. Individual outcomes and the separate 96-article confirmation role stayed protected. [Replay correction](replay/REPLAY_AMENDMENT.md) · [Figure replay](plot_recipient_age.py)
