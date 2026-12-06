# How much should cache trust cost on a miss?

A separate membership model can recover some of the gain lost by exact fallback while limiting the loss on every missed byte. The fitted signed model beats exact fallback in both clean cohorts, ties a simpler calibration on Wikipedia and loses to it on Senate proceedings. When cached values are shifted, membership calibration alone cannot recover the Wikipedia advantage over the original count model.

## Fresh article and publisher tests

Holdout roles contain 57,344 Wikipedia bytes from 56 articles and 32,768 bytes from eight U.S. Senate days. The Wikipedia audit excludes titles or bodies shared with the full original WikiText archives and reconstructs the 512 components in the known E243 held and development roles. The exact suffix scan checks 105,338,961 earlier offsets and flags 1,595 exact query contexts before final selection. The natural and shifted conditions use the same byte targets, base predictions and record depths. [Source receipt](tape-receipt.json) · [Registered experiment](PROTOCOL.md)

| Controller | Wikipedia | Senate | Wikipedia shifted | Senate shifted |
| --- | ---: | ---: | ---: | ---: |
| Frozen count | 1.5376 | 2.1311 | 1.5376 | 2.1311 |
| Exact fallback with learned rank | 1.4113 | 1.7700 | 1.5589 | 2.0359 |
| Isotonic, 0.15 budget | 1.3921 | 1.6962 | 1.5494 | 1.9929 |
| Signed additive, 0.15 budget | 1.3916 | 1.7190 | 1.5463 | 2.0050 |
| Signed product, 0.15 budget | 1.3908 | 1.7180 | 1.5457 | 2.0047 |
| Signed additive, uncapped | 1.3690 | 1.6865 | 1.5394 | 2.0003 |
| Prior positive-only membership, same rank | 1.3652 | 1.6455 | 1.5448 | 1.9854 |

Values are negative log likelihood in nats per byte, with lower values better. The prior positive-only membership is the earlier fitted increase in set probability combined with the same frozen conditional rank reader. It scores lower loss than the capped signed policy on both clean cohorts and it permits worst observed individual miss costs of **1.928** and **1.948** nats.

The capped signed additive policy saves **0.01970 [0.01662, 0.02310]** over exact fallback on Wikipedia and **0.05098 [0.04041, 0.06382]** in Senate text. Against isotonic calibration under the same cap, the Wikipedia change is **+0.00046 [−0.00069, +0.00143]**. Senate change is **−0.02287 [−0.03072, −0.01572]**. Thus the basic gain passes on both clean cohorts, and the registered requirement to beat isotonic on both fails. The intervals pair source documents over the three fitted repeats.

The largest individual miss loss under the 0.15 policy is **0.15 nats** on every panel. The uncapped version reaches **2.35** on clean Wikipedia and **2.38** on clean Senate. At the 0.15 budget, nested product features save only **0.00079** and **0.00099** nats per byte over additive on the two clean panels. All signed and isotonic repeats select the largest scale in the frozen calibration grid at that budget. The comparison therefore establishes performance at the chosen calibration boundary. [Paired decisions and miss ceilings](result.json)

## What changes when the retrieval values are unreliable?

The stress test moves the successor byte forward by one in every second eligible distant record. The new values were all visible to the query. We recompute the support and read probabilities and leave the fit unchanged. On Wikipedia the cap still improves over exact fallback on the shifted bank by **0.01257 [0.01013, 0.01531]**, but the capped system now loses to frozen count **1.5463 versus 1.5376**, after posting **1.3916** on the untouched bank. Senate still benefits under this stress. Its signed capped loss is **2.0050** versus **2.1311** for count. A guarantee for cases where support omits the answer leaves open how much loss the model can incur when the altered bank contains misleading values.

An exploratory paired audit locates most of the stress penalty on targets whose correct byte remains available. On those **41,229** Wikipedia and **23,918** Senate targets, the shifted read loses **0.169** and **0.271** nats per hit in conditional ranking, respectively. Accounting for sample size, targets with the answer in both sets explain **83%** of the Wikipedia loss increase and **69%** of the Senate increase. This shows that maintaining at least one correct candidate does not ensure it receives useful weight. The edit can reduce supporting votes or add plausible rivals even when it leaves a correct candidate in place. [Paired stress audit](run/paired-stress.json)

![A same-target comparison shows that most of the added loss comes from targets where the correct byte remains in the cache after shifting some values.](../../../docs/demo/media/signed-cache-shift.png)

On the natural bank, moving probability from the correct distant values to a wrong one costs **0.07894 [0.07569, 0.08219]** on **29,049** edited Wikipedia bytes and **0.15264 [0.13667, 0.16956]** on **17,923** edited Senate bytes. The matched wrong-value redistribution leaves the target likelihood unchanged. Restoring the original values passes tolerance. This edit holds the original support and membership estimate fixed, so the loss is attributable to the weight on a particular value inside the bank. [Worked cap and factorization](METHODS.md) · [Lean proof](MembershipFloor.lean)

![The signed reader gains likelihood as its allowable miss cost rises. The center panel shows the observed cost reaching the certified bound. The right panel shows membership calibration.](../../../docs/demo/media/signed-cache-budget.png)

The evidence favors treating membership estimation and the reliability of individual values as separate problems. The simple calibration is competitive under the clean-panel cap, and the positive-only policy remains a strong predictive reference when worst-case miss cost is unconstrained. The altered-bank Wikipedia result points to a limitation of ranking and record integrity. These fixed-base comparisons leave end-to-end learning and semantic address quality for separate tests. [Replay and job receipts](REPRODUCTION.md)
