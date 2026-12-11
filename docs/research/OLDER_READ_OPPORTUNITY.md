# How much of the older read can a selector use?

On ordinary prose, the older-enabled predictor improves the next-token
probability at **46.3%** of scored positions. Its harmful changes outweigh
its helpful changes in aggregate. Choosing the better endpoint using the
observed token gives about **7.6 millibits per byte** of hindsight
headroom. None of the tested inference-visible selectors can reliably
recover any of it relative to the local endpoint.

![Gross benefit and harm of the older read, alongside the quarter-rate hindsight and learned selectors](../demo/older-read-opportunity.png)

## Separate available benefit from usable benefit

For a target token $y$, write $d=\log p_{\mathrm{older}}(y)-\log p_{\mathrm{local}}(y)$.
Always using the older read earns $d$; the hindsight selector chooses
the better endpoint and earns $\max(d,0)$. The difference between
gross benefit and gross harm gives the signed net effect. Across
positions that share the same available features, the appropriate
quantity for choosing an endpoint is the conditional mean of $d$.
Given a full context, the mean of $d$ is the difference in KL error
relative to the true next-token distribution. Conditioning on fewer
features averages those context-specific differences. Nine small wins can be worth
less than one large loss. Lean verifies the decomposition and the
groupwise endpoint optimum.
[Lean proof](EndpointUtility.lean) · [Compiler and axiom audit](EndpointUtility.audit.txt)

| Development contrast vs. local | Gain (millibits/byte) | Paired 95% |
| --- | ---: | ---: |
| Hindsight on every useful read | +7.596 | [6.229, 8.973] |
| All harmful reads only | −9.136 | [−12.351, −6.378] |
| Always use older read | −1.540 | [−3.495, −0.097] |
| Hindsight top quarter | +7.401 | [6.124, 8.841] |
| Learned evidence selector, sign objective | −0.253 | [−0.661, 0.128] |
| Learned evidence selector, utility objective | −0.162 | [−0.483, 0.139] |
| Learned context selector, utility objective | −0.104 | [−0.308, 0.118] |
| Local entropy at the same rate | −0.151 | [−0.522, 0.132] |
| Hash at the same rate | −0.394 | [−1.040, 0.062] |

The 5% of positions with the greatest hindsight gains account for **48–69%**
of the total positive gain across the three seeds. Larger changes to
the prediction expose more opportunity and more risk. In the highest
fit-defined forward-KL bin, the gross positive change is about **0.032**
nats per token and the gross harm is **0.041**, descriptive averages
across the three seeds.

## What each selector could observe

Freeze the same three checkpoints, tokenizer, endpoint predictions,
128 fitting hosts, and 128 previously opened development hosts. Each
development seed evaluates 15,396 tokens and 32,768 original bytes.
Fit five distribution features plus 16 projected features, with 22
parameters including the intercept. The latter features come from
either recent activations or the older value displacement. One
objective learns whether the older read helped. The other learns its
signed log-score benefit. All bases, scales and fits are confined to
the fitting hosts. The fitted selectors and fixed controls each use
the older-enabled prediction on the top-ranked quarter of development
positions. The panel rank uses no targets and keeps rates matched.
An online threshold or compute saving is a separate test.

No fitted evidence selector clears the gate against local, equal-rate
hash and its corresponding context-feature selector. Both predicted
distributions have to be available for these features. The hindsight
result estimates opportunities with the exact two endpoints. It does
not establish that these opportunities can be identified at inference
or that the endpoints encode the best possible older evidence read.

## The same endpoint contrast on two separate prose sources

An endpoint-only replay on the 32-book and 32-federal-document
panels shows that the headroom is not confined to the development
hosts. Both panels are source-disjoint from the fitting hosts and
were previously used for other reader experiments. We applied the
same checkpoints and measured only the endpoints and hindsight
choices. No learned selector was applied to these panels.

| Source | Older read always | Hindsight over all helpful positions | Hindsight best quarter |
| --- | ---: | ---: | ---: |
| Books | −5.453 [−10.144, −1.120] | +13.046 [12.067, 14.249] | +12.666 [11.760, 13.958] |
| Federal documents | −1.309 [−2.781, 0.313] | +8.769 [7.659, 10.277] | +8.539 [7.334, 10.177] |

Values are millibits per byte relative to the local read. The
older-enabled prediction helps **44.5%** of positions in books
and **46.6%** in federal documents. A hindsight gate can recover
most of the observed gain at the quarter rate in both sources.
This shows that useful endpoint changes occur in both genres.
It leaves the learnability of their timing unresolved.
[Source-shift aggregate](older-read-opportunity-source-shift.json)

HiPerGator jobs 55206885_0 through _2 fit and score the three checkpoints. Job 55206968
replays the two source-shift roles.
[Development aggregate](older-read-opportunity.json) ·
[Earlier probability and logit mixtures](NATIVE_MIXTURE_PROSE.md)
