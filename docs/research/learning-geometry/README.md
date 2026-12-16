# What survives a change of coordinates?

[What transfers from phone to watch?](watch/README.md) · [Stronger counts](motion-counts/README.md) · [How much history to keep](motion-depth/README.md) · [Worked example](../../demo/results.html#count-motion)

[Memory on two new blogs](memory-blogs/README.md) · [Updating trust after each word](../../demo/results.html#memory-blogs) · [Teacher audit](teacher-information/Audit.md)

[Which parts of a teacher matter?](teacher-information/README.md) · [Correcting local odds](local-transition/README.md) · [Independent transfer](local-transition/confirmation/README.md) · [How far back does history help?](local-transition/history/README.md)

[Can the simpler model learn from the joint one?](student/README.md) · [Projection geometry](trained-control/Projection.md) · [Who benefits from memory?](memory-coverage/README.md) · [Online trust](memory-online/README.md)

[What a model uses and what it needs](trained-control/README.md) · [Interactive example](../../demo/results.html#trained-control) · [Memory for prose](prose-memory/README.md)

[When longer training context helps](motion-context/README.md) · [Try pooling predictions](../../demo/results.html#motion-context)

[Why repeated phrases deserve different bonuses](memory-odds/README.md) · [Try a probability cache](https://www.raulv.dev/KAM/results.html#memory-odds)

[When the starting point matters](motion-symmetry/README.md) · [Explore motion bins](https://www.raulv.dev/KAM/results.html#motion-symmetry)

[The first match did most of the work](neural-counts/README.md) · [Move the gate](https://www.raulv.dev/KAM/results.html#neural-counts)

[The cost of overcounting repetition](exit-cost/README.md) · [Interactive lesson](https://www.raulv.dev/KAM/results.html#exit-cost)

[When comparisons form a loop](cycles/README.md) · [Explore a triangle](https://www.raulv.dev/KAM/results.html#cycle-geometry)

[Training a specialist and measuring a learned spline](conditional-trust/README.md) · [Interactive gradient](https://www.raulv.dev/KAM/results.html#conditional-trust)

[When the order is right and confidence is wrong](reuse-calibration/README.md)

[Fixed radial attention and a query-dependent penalty](radial-replication/README.md)

[How competing tokens affect the next step](competing-tokens/README.md)

[What changes when we keep taking the locally better step?](step-transfer/README.md)

[How much can the output head learn alone?](hierarchical-head/README.md)

[Can a frozen correction replace retraining?](output-correction/README.md)

[How punctuation spacing changes the comparison](text-conventions/spacing/README.md)

[What shuffled targets change](byte-regularization/README.md)

[Why the location of the next byte changes the winner](byte-cuts/README.md)

[When angle is a shortcut](rings/README.md) · [Explore a training run](https://www.raulv.dev/KAM/results.html#rings) · [Bounded temperature and entropy](ranking-loss/ENTROPY.md)

[Why perfect rankings can have worse log loss](ranking-loss/README.md) · [Interactive three-input example](https://www.raulv.dev/KAM/results.html#ranking-loss)

[Can the same starting predictions lead to different learning paths?](key-penalty/README.md) · [The rank-one update](key-penalty/DERIVATION.md)

[Try the experiment](https://www.raulv.dev/KAM/query-scale.html) · [Compare perplexities](../BENCHMARKS.md#when-does-a-better-memory-improve-the-next-word) · [Inspect the proofs](../FORMAL_VERIFICATION.md) · [Follow the research tree](../RESEARCH_TREE.md)

Imagine changing the units of two measurements. One number becomes four times larger, the other four times smaller. Their product stays fixed. If the answer only depends on that product and an unchanged history, should the model ever change its mind?

**It did.** At one point, the correct probability was 40.13% in either set of units. Averaged over 512 training runs with Adam, the model moved from 39.38% to 56.62%. The experiment lets you inspect the four sign combinations and move along a curve where the right answer stays fixed.

![The target stays fixed as the fitted probability crosses one half. A breakdown of the excess loss separates the interaction from the remaining errors.](rectangle/rectangle.png)

## 1. From a correct interaction to a wrong answer

The two keys in this experiment are fixed. The correct log odds are $xy+0.6h$, where $h$ is a history sign. A quadratic predictor might learn $xy+0.6h+0.03x^2$. At $x=1$ the extra term contributes 0.03. At $x=4$ it contributes 0.48, enough to change the sign of a score of −0.4. This example illustrates the mechanism. The curve above comes from measured nonlinear queries.

| Question | What decided it |
|---|---|
| [Could the initial features already represent the interaction?](signs/QUERY_GEOMETRY.md) | All 512 feature maps could. Training the features still helped at a finite budget. A matched neural network was competitive. |
| [Can the same layer multiply three signs?](parity/ODD_PARITY.md) | For pure three-sign parity, a bias-free single SiLU layer has a fair-coin loss floor. A construction with four biases escapes it. Training succeeded in 494/512 Adam and 33/512 SGD runs. The matched MLP won. |
| [Did the learned product transfer?](scale/QUERY_SCALE.md) | Reciprocal rescaling reversed the advantage over affine dot attention. |
| [How much of that error comes from the interaction itself?](rectangle/README.md) | Optimizing the other three independent components while holding the mixed coefficient fixed attributes 84.5% of the loss increase for SGD and 70.2% for Adam to the remaining errors. |
| [Can we use a known symmetry?](balance/BALANCE.md) | Balancing the magnitudes before fitting a quadratic passed both shifts. Providing the product directly was simpler. |
| [Can we just remove the squares?](offdiag/OFFDIAG.md) | That helped in the original axes. Rotating the same examples by 45° put the entire signal in the difference of two squares. |
| [Can the training cloud reveal the axes?](orientation/ORIENTATION.md) | A fourth moment identified the direction in this distribution. Fixing the coefficient length alone failed. |
| [Does exposure to more scales suffice?](multiscale/MULTISCALE.md) | Exposure reduced drift, but the ordinary nonlinear query missed the stability requirement. |
| [What happens with a stronger quadratic prior?](temper/TEMPER.md) | At 1,536 updates the revised query passed at unseen factors of 1.4 and 2.4 and their reciprocals. It missed at 3.25 and 7.5. At 512 updates it missed all four. |

![Rotated training inputs, how angular error affects rescaled loss, and results with measured, inferred and known directions.](orientation/orientation.png)

**Why direction matters.** In the compact quadratic model, learning the axes from training inputs cut the excess loss at fourfold rescaling from **112.37 to 2.37** millinats per example with Adam. The same intervention took SGD from **52.82 to 1.99**. This assumes a stable hidden rotation and a nonzero fourth moment of known sign. Squared radius was a deliberate counterexample where excluding the radius term hurt.

## 2. On text, what does the model actually use?

Read “in the …” and recall seeing both “in the morning” and “the garden.” A long match can identify the exact phrase, but it can also exclude a good alternative. Three separate interventions let us distinguish access, content and confidence.

* **Access.** [Closing the read path](bank/REAL_ACCESS.md) raised log loss. [Replacing its contents](replacement/BANK_CROSS.md) with unrelated training text preserved the Web benefit. That experiment cannot attribute the gain to retrieving the right page.
* **Content.** In an [explicit lookup](lookup/README.md), swapping continuations broke the gain. Always picking the longest key lost to a simple control at equal copy weight. [Blending short and long matches](backoff/README.md) improved perplexity on three previously examined panels.
* **Confidence.** A [separate learned gate](mass/README.md) adjusted only how much to copy. It reduced the cost on words absent from memory and improved overall loss on all three panels. These two improvements were measured separately.

![Comparison of copy, longer matches and mixtures on three opened text panels.](backoff/suffix-backoff.png)

**What about teaching the decoder?** [Separating group and word decisions](teacher/TEACHER_PARTS.md) exposed a trade-off. [Four hidden directions](layers/README.md) carried both most of the word damage and most of the group benefit. [Subtracting a fixed shift](drift/README.md) gave back most of the benefit. [Sharpening the original student](sharpening/README.md) beat the corrected and sharpened student in every seed and panel. We closed this correction branch.

## 3. Is the optimizer seeing a better direction?

[Reversing a residual direction](direction/README.md) damaged the memory gate. [Adding the residual after calibration](optimization/README.md) helped, though only one panel separated it from all the matched controls. For a separate linear query on badly scaled synthetic inputs, [whitening the inputs](whitening/README.md) reduced Fisher's lead over plain gradient descent from 138.247 to 0.574 millinats. On [real text](text/README.md) the endpoint comparison with whitening remained uncertain. [Following 12 paired fits for 256 updates](duration/README.md) on fresh windows confirmed the early lead and left no resolved endpoint benefit. Matching the change in training predictions leaves compute cost unconstrained.

## Two independent transfers and a pretraining control

* [What should memory return?](publisher/README.md) On a new technical publisher, a fixed blend recovers most of the value of adapting the match length.
* [How much should the model copy?](host/README.md) A gate fitted earlier reduced average loss on 920 of 960 unseen website families. [Combining the two decisions](composition/README.md) helped on all three previously opened panels.
* [Do embeddings change the outcome?](embedding/README.md) Whitening left the nonlinear query behind dot on WikiText. A [shared wider code](tied/README.md) improved both in a separate matched design. [Holding the width fixed](width/README.md) left the effect of sharing unresolved.
* [What geometry survives a change of coordinates?](topology/RESULT.md) Neighbors and apparent loops changed while forecasts stayed fixed. [Weak fourth moments](axes/REPORT.md) also defeated an orientation correction in a controlled test.
* [What did a revision reader learn?](revision/RESULT.md) Training the recurrent encoder with variable histories widened the direct reader's lead. [The timeliness test](timing/RESULT.md) remained unresolved.

## What belongs to the reader?

[Train through a vote](responsibility/README.md) and [exchange its evidence](binding/README.md). The lookup helps predictions, and most of the observed gain was available before retraining. The tests separate what a fixed rule supplies from what the decoder learns. [The same lookup on packed counts](countread/README.md) led the text comparisons on these panels. The [packed baseline](packed/README.md) and [revision history diagnostics](revisionhistory/README.md) show why a comparison with simple predictors matters.

## What carries to a new genre?

The [frozen count and lookup comparison](historical/README.md) cleared all three controls on a new historical sample. In the separate supervised decoder, [the order of four scores](preference/README.md) explains why common shifts rarely recover the rule. A [repeat of the simplified control](factors/REPORT.md) shows how much the timing of acquisition varied by seed.

## How far does this go?

These experiments separate what a head can express, what training finds, and which changes survive a shift. The controlled results rely on explicit assumptions about the data. The text results concern small trained or frozen decoders and restricted updates. They do not establish a general KAM advantage over matched dot attention in pretraining.

Run `python3 -B verify.py` here with Python 3.10+ and NumPy to check the release hashes, Lean source and axiom records, numerical identities, and sampled points in the interactive lesson. The 230 checked statements across 19 Lean files cover mathematical specifications. Each file links to its compiler record in the [proof index](../FORMAL_VERIFICATION.md). The checks do not rerun the training jobs. The individual reports give denominators, controls and uncertainty.
