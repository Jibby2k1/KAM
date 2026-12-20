# When does memory improve a prediction?

A model may have room to express a better answer, discover which record matters, and still learn an update that barely changes its predictions. We followed the original one-pass retrieval question down four branches. Each branch pairs a positive result with the control that limits its interpretation.

**What does error entropy miss?** Compare two forecasts, trace the learned correction through five groups of weights, and test whether neighbors improve predictions. [Proofs and scores](learning-geometry/criteria/) · [Change the width](https://www.raulv.dev/KAM/criteria.html)

**Does a useful clue make a useful training signal?** Swap embeddings and layers, then compare two training steps of equal length. [Results and proofs](learning-geometry/teaching/) · [Interactive training step](https://www.raulv.dev/KAM/teaching.html)

**Where do the useful errors occur?** Keep the error histogram fixed and change which contexts receive those errors. Then compare learned states with a two-token correction and a direct lookup. [Predictions, controls and proofs](learning-geometry/error-neighbors/) · [Interactive experiment](https://www.raulv.dev/KAM/error-neighbors.html)

**Which parts need to learn from the answer?** We mapped the loss to model components, checked what confidence and vocabulary biases can repair, then trained the output matrix and the other parameters with different signals. [Readout study, controls and proofs](learning-geometry/readout/) · [Interactive swaps](https://www.raulv.dev/KAM/readout.html)

**Does memory slow learning or change what gets learned?** Known word frequencies let us measure the destination of training. A second test changes which tokens teach the model while keeping the total learning weight constant. A third changes the lookup key with the memory disconnected. [Training dynamics, proofs and edited prefixes](learning-geometry/compensation/) · [Interactive example](https://www.raulv.dev/KAM/compensation.html)

**What happens when memory supplies the right word?** A learned rule predicted when to trust three votes. A separate test showed that training with a fixed mixture reduced the standalone reader’s learning signal on correct suggestions. They accounted for 97% of the Web deficit and 95% on technical writing. No projected hinge advantage passed. [Evidence, derivation and controls](learning-geometry/votes/) · [Interactive example](https://www.raulv.dev/KAM/votes.html)

**How much of a rule can a simple reader use?** · [Interactive lesson](https://www.raulv.dev/KAM/decoding.html) · [Study and proofs](learning-geometry/decoding/)

Freeze the bilinear reader at five stages. Every stage preserves the input. The useful interaction becomes easier to read as training proceeds. A reversible change of units moves a kernel score without changing a single forecast. Whitening removes that ambiguity in this experiment. A broad Gaussian connects the matrix score to a projection of the rule.

**Which errors show us what the model has yet to learn?** · [Interactive example](https://www.raulv.dev/KAM/errors.html) · [Proof and tests](learning-geometry/errors/)

The same error distribution can conceal opposite rules. Measuring errors against pairs of clues helps reveal them, but a shortcut can fool that measurement. Separating interactions from linear cues improved early learning on generated data. The [optimizer experiment](learning-geometry/errors/steps/) also found that identical predictions after one update can lead to very different learning curves.

**Can the reader use information already in its state?** · [Bend a query](https://www.raulv.dev/KAM/levels.html) · [Learning curves, proofs and controls](learning-geometry/levels/)

One branch holds the reader fixed and changes what evidence contains. Another holds the evidence fixed and changes which interactions the reader can learn. A spline and ReLU recovered every address in the paired task. Their learning paths differed. On text, every measured gain fell below the practical threshold.

**If a vote helps at prediction time, does it teach the weights?** · [Run the cancellation example](https://www.raulv.dev/KAM/training.html) · [Compare training and test access](learning-geometry/training/) · [Proof](learning-geometry/training/proof/)

The three-vote result led to 36 new fits. We switched memory on and off independently during training and evaluation. With the same lookup at evaluation the training advantage was small and changed sign across text families. Withdrawing the vote exposed no improvement in the weights. A learned change in sensitivity can appear even when the two deployed forecasts agree exactly.

**What does a useful memory have to store?** · [Measure three votes](learning-geometry/mean/) · [Follow learning](learning-geometry/mean/roles.svg) · [Bound predictable gains](learning-geometry/mean/conditional/) · [Test agreement](learning-geometry/mean/centering/) · [Interactive lesson](https://www.raulv.dev/KAM/mean.html)

**Whose mistakes did the model learn to fix?** · [Reverse query and reference](learning-geometry/symmetry/proof/) · [Change training exposure](learning-geometry/symmetry/) · [Bound the gain with hindsight](learning-geometry/symmetry/bound/) · [Interactive counterexample](https://www.raulv.dev/KAM/roles.html)

**Did learning from errors help on new examples?** · [Follow the learning curves](learning-geometry/partners/learning.svg) · [Hold out matching groups](learning-geometry/partners/) · [Verify the four-point kernel](learning-geometry/partners/kernel/)

**Which errors belong together?** · [Compare two pairings](https://www.raulv.dev/KAM/width.html) · [Derive when entropy measures alignment](learning-geometry/width/entropy/) · [Check the cost of changing a prediction](learning-geometry/order/correction/)

**What does a useful memory have in common with the question?** · [Select equally many past errors](learning-geometry/order/#why-try-one-token-back) · [Give the previous token more weight](https://www.raulv.dev/KAM/lag.html) · [Find where the model uses it](learning-geometry/order/#where-did-the-dependence-arise)

**What survives a vocabulary adjustment?** · [Cancel the bias with a pair of passages](learning-geometry/axis/assignment/) · [Find the best possible adjustment](learning-geometry/axis/calibration/) · [Try a shared table](https://www.raulv.dev/KAM/bias.html)

**What changes if we start with token frequencies?** · [Matched training, geometry and controls](learning-geometry/axis/frequency.md) · [The key translation symmetry](learning-geometry/axis/keys/)

**What changed during pretraining?** · [Separate a shared direction from a stretch](learning-geometry/axis/) · [Explore the angles](https://www.raulv.dev/KAM/axis.html) · [When better votes give worse probabilities](learning-geometry/axis/neighbors.md)

**Does curvature reach the output?** · [Trace a query through attention](learning-geometry/query-path/) · [Change the control direction](https://www.raulv.dev/KAM/results.html#query-path)

**The cost of moving a forecast** · [From score changes to exact loss bounds](learning-geometry/score-geometry/) · [Move three scores interactively](https://www.raulv.dev/KAM/results.html#step-cost)

**What changes during adaptation?** · [Test a vocabulary correction on two new projects](learning-geometry/credit-replica/) · [Move the scores together](https://www.raulv.dev/KAM/results.html#credit-replica)

**A prospective test** · [Forecast new losses from the mix of transitions](learning-geometry/credit-forecast/) · [Compare estimates with observations](https://www.raulv.dev/KAM/results.html#credit-forecast)

**Which examples matter?** · [How the test mix changes the conclusion](learning-geometry/credit-composition/) · [Change the mix interactively](https://www.raulv.dev/KAM/results.html#credit-composition)

**Credit assignment** · [Separate head confidence from decoder difficulty](learning-geometry/credit-ranking/) · [View the experiment](https://www.raulv.dev/KAM/results.html#credit-ranking)

**Learning short addresses** · [When a weaker predictor makes a better partner](learning-geometry/learned-addresses/) · [See the reversal](https://www.raulv.dev/KAM/results.html#learned-addresses)

**Continuation identity** · [What the count table contributes on separate documents](learning-geometry/continuation-identity/) · [Swap the labels](https://www.raulv.dev/KAM/results.html#continuation-identity)

**Uncertainty** · [A controlled geometry that failed to carry over to natural text](learning-geometry/uncertainty-distance/) · [Step through training](https://www.raulv.dev/KAM/results.html#uncertainty-distance)

**Routing** · [Where the learned blend failed](learning-geometry/support-routing/) · [Worked example](https://www.raulv.dev/KAM/results.html#support-routing)

**New publisher** · [Two imperfect forecasts on The Carpentries](learning-geometry/carp-count/) · [Why the blend works](https://www.raulv.dev/KAM/results.html#carp-count)

**Short histories** · [Where a count table helps the small decoder](learning-geometry/short-count-blend/) · [Worked example](https://www.raulv.dev/KAM/results.html#short-count-blend)

**Training exposure** · [Does an interaction follow the data?](learning-geometry/training-crossover/) · [Geometry after removal](learning-geometry/operator-traces/) · [Explore five checkpoints](https://www.raulv.dev/KAM/after-the-branch.html)

**Learning by parts** · [Temporary branches and weight swaps](learning-geometry/weight-swaps/) · [Change the odds](https://www.raulv.dev/KAM/results.html#weight-swaps)

**Output interpretation** · [Punctuation mass and conditional choice](learning-geometry/punctuation/) · [Combine two forecasts](https://www.raulv.dev/KAM/results.html#punctuation-split)

**Learned query functions** · [Training with a bend and switching it off](learning-geometry/bend-removal/) · [See all nine comparisons](https://www.raulv.dev/KAM/results.html#bend-removal)

**Learning dynamics** · [Starting weights and example order](learning-geometry/starting-weights/) · [Explore the initial plane](https://www.raulv.dev/KAM/results.html#starting-weights)

**Forecast averaging** · [Separating partner quality from averaging](learning-geometry/forecast-pooling/) · [Change the forecasts](https://www.raulv.dev/KAM/results.html#forecast-pooling)

**Learning by parts** · [When should a run end?](learning-geometry/continuation/) · [Worked probability example](https://www.raulv.dev/KAM/results.html#continuation)

**Separating direction and length** · [Why two individually costly changes worked together](learning-geometry/step-parts/) · [Worked Reuters example](https://www.raulv.dev/KAM/results.html#step-parts)

**Learning the update** · [Can identical predictions lead to different learning?](learning-geometry/relative-step/) · [Scores and geometry](https://www.raulv.dev/KAM/results.html#relative-step)

**Repeated phrases** · [Does the benefit survive a stricter overlap filter?](learning-geometry/span-check/)

**Removing the correction** · [When passage choices help](learning-geometry/window-shift/) · [Choose the edits](https://www.raulv.dev/KAM/results.html#window-shift)

**Reciprocal preference** · [Four scores for each pair](learning-geometry/reciprocal/) · [Why the wrong words matter](https://www.raulv.dev/KAM/results.html#reciprocal)

**Layer placement** · [Swapping versus shuffling](learning-geometry/layer-placement/) · [Rotate a matched response](https://www.raulv.dev/KAM/results.html#layer-placement)

**Vocabulary geometry** · [Opposition across independent starts](learning-geometry/fisher-offset/) · [Remove the correct word](https://www.raulv.dev/KAM/results.html#fisher-offset)

**Gradient paths** · [Replaying the correction](learning-geometry/gradient-coupling/) · [Try the scalar model](https://www.raulv.dev/KAM/results.html#gradient-coupling)

**Learning in parts** · [Separating the affine component and the bend](learning-geometry/query-onset/) · [Switch them on and off](https://www.raulv.dev/KAM/results.html#query-onset)

**Training order and initialization** · [Can models share a learned correction?](learning-geometry/readout-factor/)

**Weight transfer** · [Matching directions across models](learning-geometry/readout-matching/)

**Context and confidence** · [What one multiplier per prediction can explain](learning-geometry/prefix-confidence/)

**Calibration and geometry** · [Resetting lengths and changing confidence](learning-geometry/length-calibration/)

**Testing the axes** · [Length, rotation and separation](learning-geometry/rotation/)

**Learned axes** · [Four-corner geometry](learning-geometry/angles/) · [Real attention and prediction](learning-geometry/native-cycles/)

**Offsets and directions** · [Factorial training](learning-geometry/offsets/) · [Key preference and information](learning-geometry/key-preference/) · [Four cycles](learning-geometry/attention-cycles/)

**Learning with fixed parts** · [Training comparison](learning-geometry/plasticity/) · [What can change coordinates?](learning-geometry/bend-coordinates/)

**Gradient balance** · [Recover the discarded direction gradient](learning-geometry/gradient-balance/)

**Crossings in text** · [Which inputs actually change sides?](learning-geometry/boundary-crossing/)

**Boundary crossings** · [When a bend changes sides](learning-geometry/curve-sweep/)

**Factor exchange** · [Which changes matter for loss](learning-geometry/curve-exchange/)

**Layer attribution** · [Where the curve benefit grows](learning-geometry/curve-parts/)

**Bend geometry** · [Strength, direction and location](learning-geometry/curve-factors/)

**Learning dynamics** · [When the curves start helping](learning-geometry/curve-time/)

**Shrinkage** · [How far to move toward attention weighting](learning-geometry/fit-blend/)

**Fitting attention** · [Sample size and variation across fits](learning-geometry/fit-variation/)

**Query directions** · [Visibility before training](learning-geometry/visible-directions/) · [Replace a learned curve with an affine fit](learning-geometry/affine-query/)

**Attention geometry** · [Which movements change routing?](learning-geometry/key-metric/) · [Rotate the query](https://www.raulv.dev/KAM/results.html#key-metric)

**Query components** · [Constant shift versus input response](learning-geometry/mean-query/) · [Quarter-turn intervention after one step](learning-geometry/quarter-step/)

**Source dependence** · [Matching the predictions](learning-geometry/matched-sources/) · [Updating trust in a query correction](learning-geometry/branch-trust/)

**Angular geometry** · [When the smaller weights explain most directional variation](learning-geometry/query-turn/)

**Optimizer trajectories** · [When the early advantage disappears](learning-geometry/update-direction/)

**Equivalent predictors** · [Why removing the same named branch can give different answers](learning-geometry/query-centering/)

**Query transfer** · [Why restoring the same weights can change sign](learning-geometry/branch-transfer/)

**Memory detail** · [Information versus regret](learning-geometry/run-memory/) · [Training the deployed conditional loss](learning-geometry/specialist-loss/)

**Local memory** · [How formatting predictions adjust to unfamiliar code](learning-geometry/local-formatting/)

**Spline direction** · [Why weakening the bends cannot rescue these predictions](learning-geometry/spline-lift/)

**Optimizer coordinates** · [Identical starting predictions, different learning directions](learning-geometry/optimizer-basis/)

**First-update geometry** · [Shared magnitude and sign contrast](learning-geometry/paired-directions/)

**Strength and diversity** · [Every pairing of 16 starts](learning-geometry/pair-diversity/)

**Online trust and model count** · [One bit per window and the stronger control](learning-geometry/sequence-trust/)

**Direct specialist scores** · [What improved on BillSum and Reuters](learning-geometry/space-specialist/)

**Passage exposure** · [Changing which passages enter training](learning-geometry/passage-exposure/)

**Is specialization stable?** · [Expert choice across 16 fits](learning-geometry/expert-choice/)

**Dividing the prediction task** · [Repeated spaces](learning-geometry/formatting-loss/) · [A specialist with a loss bound](learning-geometry/run-head/)

**Training and evaluation disagree** · [Query branch reversal](learning-geometry/training-reversal/) · [Information and base-rate errors](learning-geometry/space-forecast/) · [Change the reference forecast](https://www.raulv.dev/KAM/results.html#space-forecast)

**Learning by parts over time** · [Local gradients, token pairing and 224 models](learning-geometry/local-training/) · [Explore the figures](https://www.raulv.dev/KAM/results.html#local-training)

**Learning by parts** · [Agreement before training](learning-geometry/initial-alignment/) · [See all 16 starts](https://www.raulv.dev/KAM/results.html#initial-alignment)

**From gradients to steps** · [Sharp scalar bound and training replay](learning-geometry/first-adam-step/) · [See the sensitive range](https://www.raulv.dev/KAM/results.html#first-adam-step)

**Two ways to change attention** · [Reversible reranking and entropy slope](learning-geometry/reversible-attention/) · [Move the query and scale separately](https://www.raulv.dev/KAM/results.html#reversible-attention)

**Paired query geometry** · [What changed predictions?](learning-geometry/paired-queries/) · [See the interventions](https://www.raulv.dev/KAM/results.html#paired-edits)

**Query curves on text** · [Six training arms and frozen edits](learning-geometry/query-splines/) · [See the curves develop](https://www.raulv.dev/KAM/results.html#query-curves)

**Learned bends and experts** · [Binding geometry, shortcuts and initialization](learning-geometry/spline-binding/) · [Test the two-bend identity](https://www.raulv.dev/KAM/results.html#spline-binding)

**Decision preservation** · [Which loss gains survive keeping the top choice?](learning-geometry/protected-confidence/)

**Supervision** · [Separating teacher signals from the fitting rule](learning-geometry/teacher-targets/) · [Trace the mixture](https://www.raulv.dev/KAM/results.html#teacher-targets)

**Optimizer geometry** · [Which results survive rotating the axes?](learning-geometry/frame-rotation/) · [View paired starts](https://www.raulv.dev/KAM/results.html#frame-rotation)

**Learning direction** · [How far rescaling can go](learning-geometry/teacher-directions/) · [See the paired fits](https://www.raulv.dev/KAM/results.html#teacher-directions)

**Publisher transfer** · [rOpenSci and direct label controls](learning-geometry/ropensci-confidence/) · [Compare predictions](https://www.raulv.dev/KAM/results.html#ropensci-confidence)

**Sensitivity** · [When two weights cancel](learning-geometry/cancellation/) · [Rotate an edit](https://www.raulv.dev/KAM/results.html#cancellation)

**Shared weights** · [What repeats across training starts?](learning-geometry/reader-directions/) · [Compare the fitted directions](https://www.raulv.dev/KAM/results.html#reader-directions)

**Forecast geometry** · [The exact midpoint criterion](learning-geometry/confidence-midpoint/README.md) · [Change the outcome frequency](https://www.raulv.dev/KAM/results.html#confidence-midpoint)

**Context-dependent confidence** · [How much survives calibration?](learning-geometry/calibrated-history/README.md) · [Compare the edits](https://www.raulv.dev/KAM/results.html#calibrated-history)

**Learning a history signal** · [Readers on the same decoder](learning-geometry/history-readers/README.md) · [Watch the learning curves](https://www.raulv.dev/KAM/results.html#history-readers)

**History feedback** · [Fresh technical articles](learning-geometry/history-transfer/README.md) · [Separate confidence from preference](https://www.raulv.dev/KAM/results.html#kube-history)

**Distribution shift** · [Where a calibration guarantee ends](learning-geometry/step-bound/README.md) · [Change the mix of texts](https://www.raulv.dev/KAM/results.html#step-bound)

**Optimizer geometry** · [Why the right direction can still lose](learning-geometry/binary-step/README.md) · [Explore the measured steps](https://www.raulv.dev/KAM/results.html#binary-step)

**Learning over time** · [When does the signal change direction?](learning-geometry/novelty-turn/README.md) · [Compare the two learning curves](https://www.raulv.dev/KAM/results.html#novelty-turn)

**Confidence and probability** · [How scale affects loss even at fixed rank](learning-geometry/shared-scale/README.md) · [Try the shared scale](https://www.raulv.dev/KAM/results.html#shared-scale)

**Gradient feedback** · [When can training counteract a stored gradient?](learning-geometry/gradient-feedback/README.md) · [Change which parts respond](https://www.raulv.dev/KAM/results.html#gradient-feedback). The controlled comparisons separate training feedback from batch order and corpus changes.

**Delayed effects** · [What remains after copying the weights?](learning-geometry/delayed-update/README.md) · [Change the optimizer memory and decay](https://www.raulv.dev/KAM/results.html#delayed-update). Three controls separate the effects of stored gradients, helper calibration and token frequency.

**Optimizer memory** · [One step](learning-geometry/one-step/README.md) → [What survives 64 further steps?](learning-geometry/optimizer-memory/README.md) · [Swap the two states](https://www.raulv.dev/KAM/results.html#optimizer-memory). The initial effect can reverse in the weights while persisting in the optimizer.

**Learning branch** · [One shift, nine weights](learning-geometry/scalar-feedback/README.md) → [Where the change enters the decoder](learning-geometry/one-step/README.md) → [Try the measured interventions](https://www.raulv.dev/KAM/results.html#one-step). The second feed-forward block recovered 48% of the conditional gain when restored alone at update 512. This is a local effect shared by both attention rules.

![Four linked research questions with the controlled ranking bound, two-candidate swap information, paired Fisher comparison and trust under changing facts](../demo/research-tree.png)

The basketball ranges span two readers and two column orders. The learning row gives a paired 95% interval. The scales differ between rows. [Dataset scorecard](BENCHMARKS.md) · [First-principles course](https://www.raulv.dev/KAM/) · [Proof catalog](FORMAL_VERIFICATION.md)

## Which part of the system produces the right answer?

* **Change only the reader.** Adding the fixed lookup supplies most of the measured loss reduction. [Keep that reader fixed and retrain](learning-geometry/responsibility/README.md) to isolate the smaller training effect.
* **Change only the association.** The lookup follows the [four edited prefixes](learning-geometry/binding/README.md) before training. A stable preference can explain why it sometimes stops following the rule. Without the reader, an [optimal bias](learning-geometry/preference/README.md) cannot repair incorrectly ordered scores.
* **Change the reference model.** [Fit short counts](learning-geometry/packed/README.md) in the decoder’s saved weight budget. They predict the next token better on both opened panels. [Put back the same lookup](learning-geometry/countread/README.md) and loss falls further. It also helps on [historical prose](learning-geometry/historical/README.md) with all settings frozen.
* **Change the history.** The direction of earlier forecast errors [helps on some large revisions](learning-geometry/revisionhistory/README.md). Which source recently won is harder to establish.

## What if the model learned the right rule in the wrong coordinates?

* **Transfer.** [Choose a continuation](learning-geometry/publisher/README.md) and [choose the memory weight](learning-geometry/host/README.md) transferred independently. [The combined rule](learning-geometry/composition/README.md) improved three already opened panels.
* **Joint learning.** [Whitened embeddings](learning-geometry/embedding/README.md) and [shared codes](learning-geometry/tied/README.md) → [width and sharing separated](learning-geometry/width/README.md) → [scorecard](BENCHMARKS.md#did-the-nonlinear-query-improve-pretraining). The nonlinear query remains behind dot on WikiText.
* **Representation.** [Two and three signs](learning-geometry/parity/ODD_PARITY.md) → [change units](learning-geometry/rectangle/README.md) → [rotate the axes](learning-geometry/offdiag/OFFDIAG.md) → [recover the orientation](learning-geometry/orientation/ORIENTATION.md).
* **Memory.** [Replace the page](learning-geometry/replacement/BANK_CROSS.md) → [swap the returned words](learning-geometry/lookup/README.md) → [blend keys](learning-geometry/backoff/README.md) or [learn the copy weight](learning-geometry/mass/README.md).
* **Teaching.** [Separate group and word loss](learning-geometry/teacher/TEACHER_PARTS.md) → [patch hidden states](learning-geometry/layers/README.md) → [test sharpening](learning-geometry/sharpening/README.md). The correction lost to the simple control.
* **Optimization.** [Change the coordinates](learning-geometry/whitening/README.md) → [measure on text](learning-geometry/text/README.md) → [test 256 updates](learning-geometry/duration/README.md). Matching the training KL left a small endpoint gap with whitening whose interval crossed zero.

## 1. Representation → what can a head express?

**Start with the same keys.** A radial score can keep a ranking and change the probability distribution. An extra direction in probability space helps only if it survives the value read. [Rank, convex hull and value geometry](LEARNING_THE_GEOMETRY_OF_RETRIEVAL.md)

**Change the representation.** With two fixed keys and four additive query views, an affine score can get at most three strict rankings right. A product feature gets four. A contextual encoder can already introduce such an interaction. [Proof and matched controls](NONLINEAR_QK_EVIDENCE_BINDING.md)

**Check whether learning uses that freedom.** Strong metadata controls absorb most of a nonlinear candidate rescoring advantage on opened text. DataCite leaves the incremental nonlinear benefit unresolved. [Candidate study](CANDIDATE_GEOMETRY.md)

## 2. Evidence → what changes the answer?

**Find it.** Missing a supporting passage in corpus search differs from failing to rank it within the available pool. The [retrieval scorecard](BENCHMARKS.md) separates search, paired ranking and answering on HotpotQA, MuSiQue and related tasks.

**Move it.** On WikiSQL, restoring the original contribution of omitted evidence values beats equal-dose alternatives. The corresponding 2Wiki intervention misses its transfer criterion. [Causal value controls](OMITTED_EVIDENCE_VALUES.md)

**Locate it.** In SQUALL, a direction fitted from other articles carries almost all of a particular answer-switch effect. In basketball recaps, a shared direction carries very little. A direction specific to the two numbers carries 38–44% at block 24. The tasks and contrasts differ. [SQUALL](SQUALL_SUBSPACE_TRANSFER.md) · [SportSett activations](BALANCED_CHANNEL.md#where-in-the-model-does-the-preference-change)

**Follow a missing direction.** Remove the number-pair component at block 24. Four blocks later it is directly readable again, yet retaining that component alone carries just 38% of the remaining final change. [Interactive layer trace](https://www.raulv.dev/KAM/receiver-rewrite.html) · [What the proof establishes](RESIDUAL_TRANSPORT.md)

**Ask what the information means.** Readers track time labels even when the numbers beneath them have been exchanged. Information about the query survives an incorrect answer key. A signed log score distinguishes agreement with the displayed evidence from agreement with the historical record. [Payroll intervention and proof](BALANCED_CHANNEL.md) · [Interactive probability map](https://www.raulv.dev/KAM/balanced-channel.html)

## 3. Learning → what actually reduces loss?

**Start with token prediction.** Changing input features and tokenization can alter how quickly models learn local patterns. The largest improvement under one budget need not persist at another. [Embeddings](BROADER_INPUT_EMBEDDING_SCORECARD.md) · [Longer training](LONGER_INPUT_EMBEDDING_SCORECARD.md)

**Separate the readout from the decoder.** Retaining the native mass assigned to previously seen tokens lets a reader redistribute predictions among them while preserving probabilities outside the set. This transferred to APNIC. Training the decoder can still change the original probabilities. [Mass conservation and controls](MASS_CONSERVING_READER.md)

**Separate direction from size.** Under matched prediction changes during training, full Fisher beats Adam 0.03 on an opened web panel. The advantage over the diagonal approximation is unresolved in the original coordinates and larger after rotating the inputs. The difference between alignment and the price of redistributing probability explains why a lead can shrink. [Learning curves, proof and rotation test](ONLINE_FISHER.md) · [Rotate a worked example](https://www.raulv.dev/KAM/fisher-coordinates.html)

**Hold the learned weights fixed.** The conditional reader lowers overall perplexity against stock copying on APNIC and DataCite. The original diagonal Fisher stays competitive. Stock copying wins on tokens in memory and loses on the remainder. [Prediction breakdown](ONLINE_FISHER.md#does-the-result-transfer-to-other-publishers)

**Exchange the pieces.** The original copier supplies the better estimate of whether a word belongs to memory. The learned receiver supplies the better probabilities among remembered words. Crossing those choices gives a larger improvement than changing the optimizer on the two opened publishers. [Eight combinations and a proof](SUPPORT_SPLIT.md)

**Test the resulting prediction once.** Keeping the copier's estimate of a hit and the learned probabilities among remembered tokens beat both original forecasts on a new publisher. The result held in all three seeds on 23 SRON articles. [Independent test and code](SPLIT_CONFIRM.md) · [Conditions for a shift to preserve both gains](HYBRID_SHIFT.md)

[![The two development sources and the independent SRON test show positive gains against both parent readers.](../demo/transfer-plane.png)](SPLIT_CONFIRM.md)

**Ask what the shape of the forecast reveals.** Two ideas follow from separating the hit probability from the choice of a word.

- **Read the signal.** A product can use a clue whose meaning reverses with context. The [controlled separation](SIGNED_ODDS.md) survived a [generated test but failed on text](odds_example/README.md). Entropy and disagreement did help. A frozen membership predictor improved perplexity on all 63 articles from a new publisher under each of three fits. Words outside memory got worse as a group. [Transfer and controls](MEMBERSHIP_CONFIRM.md) · [Move a point in the probability triangle](https://www.raulv.dev/KAM/entropy.html)
- **Train the decoder.** Predicting membership and choosing a token are [orthogonal at the output](CREDIT_GEOMETRY.md). The same gradients partly opposed one another in the decoder. Teaching membership explicitly [failed to improve standalone loss reliably](NATIVE_CREDIT.md). The [regret identity](NESTED_REGRET.md) distinguishes available information from what a learned rule achieves.

[![Learning to trust memory improved the frozen reader. Teaching the same decision to the decoder left an unresolved gain.](../demo/learning-tree.png)](MEMBERSHIP_CONFIRM.md)

**Test the explanation.** Reflecting the entropy signal revealed a [label-independent cost](GAP_INTERVENTION.md). Every mixture of the 63 whole letters retains an average advantage. Allow the mix of misses in each letter to change and a tie becomes possible. [Find the closest shift](FINITE_SHIFT.md) · [Recreate this branch diagram](learning_tree.py)

**What could a copy gate express?** A gate that mixes a fixed decoder with memory can only raise the total probability of remembered words. Removing the reader's ability to go lower barely changes loss. Individual remembered words still expose a frequent difference in what can be expressed. [Drag a prediction through the reachable region](https://www.raulv.dev/KAM/mixture.html) · [Exact geometric limit and GPU checks](MIXTURE_BOUNDARY.md)

**Enforce the full geometric constraint.** The same prediction minimizes total variation and forward KL to the reader. That projection slightly improved actual log loss on both opened publishers. It kept more probability on remembered words, at a cost on misses. [Closest imitation and scores](MIXTURE_PROJECTION.md)

**Fit the gate.** Does the extra freedom help with new text? On 65 new essays a mixer using the original copy votes beat three equally sized gates. [Compare the four fitted predictions](MATCHED_GATES.md)

* **Change each part separately.** Both isolated changes hurt. The pair helped. [See all four combinations and the sign proof](GATE_SWAP.md)
* **Ask how much a word teaches.** Two components that make similar predictions leave much of the gate’s choice hidden. [Move the distributions](https://www.raulv.dev/KAM/overlap.html) · [Derive the learning rate of a scalar EM update](MIXTURE_CURVATURE.md) · [Compare the gate coordinates](MIXTURE_WARP.md)
* **Replace what the gate sees.** On 84 articles, two simple vote statistics beat two learned summaries. Deleting both hurt. [Trace the interventions](GATE_CUES.md) · [See why gains can occur with zero new information](https://www.raulv.dev/KAM/cue-bound.html)
  * **Measure the disagreement.** A 50–50 blend beat both gates. [Compute the midpoint bonus](CUE_MIDPOINT.md) · [Locate the peak from two scores and two slopes](CUE_OPTIMUM.md)
  * **Follow the gates through training.** The simpler inputs led early. Learned inputs caught up while Peak lost ground. The probability average gained relative to Peak even though the bonus for mixing never grew appreciably. [Four checkpoints and a mismatch test](GATE_LEARNING.md)
    * **Separate the inputs from their scale.** Cross four decoder ages with four cue ages. The learned computation transfers while the unmodified gate incurs a large loss. [See the 48 cells](GATE_TRANSPORT.md)
      * **Preserve the forecast.** Fisher weighting improves agreement with the reference on all three panels. On Web the actual words favor ordinary mapping. [Explain the reversal](FISHER_FORECAST.md) · [Prove the finite information identity](CUE_FINITE_FISHER.md)
  * **Freeze the average.** A held publisher confirms the gain in six tests, even with two-gate controls. [Inspect the intervals](FORECAST_BLEND.md) · [Change the examples](https://www.raulv.dev/KAM/forecast-geometry.html)
    * **Train without a memory at evaluation.** The stronger teacher helps the student predict the group but costs more within that group. [Compare nine students](DECODER_TEACHER.md)
* **Move the fitted coefficients.** Under ten local EM updates the slowest displacement retained 96% for the floor gate and 13% for original votes. [See all 168 tests](MIXTURE_SPECTRUM.md)
* **Use that information in Adam.** The proposed diagonal failed its five-control test. Replaying the amount and timing of Adam’s prediction changes accounted for most of the gap. [Follow the optimizer trajectories](GATE_ADAM.md)

**Change the learning rule.** Using actual hits instead of predicted mass to compute the training loss curvature does little beyond a shuffled control on opened web data. The readout has a clear improvement even where the proposed optimizer change fails. [Observed Hessian and predictive Fisher](HIT_CURVATURE.md)

## 4. Changing facts → which source deserves trust?

**Start with known reliability.** The signed recurrent update learns useful interactions on simulated reports. Removing or corrupting the validation signal changes its advantage over a recurrent control. [Controlled reliability](../../scripts/replay_inputs/hidden_source_reliability/RESULT.md)

**Follow it into real revisions.** A matched GRU leads on the initial held-source GDP comparison. Restricting very large changes helped on some shock subsets. The result depends on the source and on which revisions are scored. [GDP transfer](../../scripts/replay_inputs/native_gdp_source_trust/RESULT.md) · [Other revision datasets](BENCHMARKS.md#training-a-capped-signed-gate-on-fresh-consumption-revisions)

## What this supports

These results separate expressivity, causal use of information and predictive learning. The proofs give exact statements for specified representations or probability models. The interventions and optimizer studies measure particular components, often with fixed readers or reused development data. A broad pretraining advantage for nonlinear KAM over matched dot attention remains unestablished.
