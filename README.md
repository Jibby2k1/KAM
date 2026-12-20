# Kernel Adaptive Memory

[![Kernel Adaptive Memory. A query, four keys, and a learned metric illustrated by elliptical contours.](docs/demo/media/kam-cover.png)](https://www.raulv.dev/KAM/)

[**Start the first-principles course**](https://www.raulv.dev/KAM/) · [**Visual research archive**](https://www.raulv.dev/KAM/research-archive.html) · [**KAM results in plain English**](https://www.raulv.dev/KAM/results.html) · [**Watch the 30-second explainer**](https://www.raulv.dev/KAM/radial.html#explainer) · [Benchmark scorecard](docs/research/BENCHMARKS.md) · [Results and evidence](docs/research/RESULTS.md) · [Formal verification](docs/research/FORMAL_VERIFICATION.md)

Kernel Adaptive Memory (KAM) studies how attention reads from the current context and from persistent learned supports. The research repository also contains separate experiments on one-pass evidence retrieval and temporal revision memory.

**Can a worse forecast have lower error entropy?** [Change the kernel width](https://www.raulv.dev/KAM/criteria.html) while the predictions stay fixed. [Explore the proof and the reader layer swaps](docs/research/learning-geometry/criteria/).

**Can a model teach itself what it already knows?** [Turn a training step](https://www.raulv.dev/KAM/teaching.html) and see why reading a useful signal can be easier than learning from it. [Component swaps, scores and proofs](docs/research/learning-geometry/teaching/).

**Can two identical sets of mistakes teach opposite lessons?** [Exchange eight errors](https://www.raulv.dev/KAM/error-neighbors.html) and see how the same advice becomes harmful. On real text, short suffixes were competitive with a full hidden state for this extra correction. [See the tests and proofs](docs/research/learning-geometry/error-neighbors/).

**Where does the cost of learning with memory show up?** A large change to an embedding can matter less than a small change in how the model scores a word. [Swap the output weights](https://www.raulv.dev/KAM/readout.html) or [follow the experiment from geometry to retraining](docs/research/learning-geometry/readout/).

**When can a good forecast hide a wrong first choice?** A reader and its memory can give the exact 55% probability together while the reader alone learns 47%. [Change the balance yourself](https://www.raulv.dev/KAM/compensation.html) or [follow the math from the learning target to a neural network](docs/research/learning-geometry/compensation/).

**Can a correct suggestion make learning harder?** Three memory votes improved Web perplexity from 229.60 to 215.02 for an ordinary dot reader. When we also trained with those votes and then removed them, perplexity rose to 239.61. [Try the probability triangle](https://www.raulv.dev/KAM/votes.html) or [see the paired training results and proofs](docs/research/learning-geometry/votes/).

**Can a model learn without gaining information about the answer?** [Change the hidden coordinates](https://www.raulv.dev/KAM/decoding.html). In a small two-clue task, the reader kept all the clues from initialization. The share of the rule available to a linear combination of its features rose from 29% to 93%. [Study, controls and proofs](docs/research/learning-geometry/decoding/).

**Can errors hide an unlearned rule?** [Change the rule yourself](https://www.raulv.dev/KAM/errors.html). A shortcut can erase an error signal while making predictions worse on new data. Removing its influence from a training penalty helped a spline reader learn sooner. A bilinear reader still finished ahead. [Read the proof and comparisons](docs/research/learning-geometry/errors/).

**Where should attention bend?** [Try the two-key puzzle](https://www.raulv.dev/KAM/levels.html). On a controlled assignment task, a spline and a ReLU each learned the missing interaction perfectly. In a separate test the spline learned the rule earlier. In a small language model the spline changed attention often and improved perplexity only slightly. [See what changed during training](docs/research/learning-geometry/levels/).

**Does training with memory help?** [Compare four forecasts](https://www.raulv.dev/KAM/training.html) from the same two readers. Adding three votes improved prediction on five previously examined datasets. Training with the same votes did not clear the gain threshold. [Results, information-theoretic diagnostics and proof](docs/research/learning-geometry/training/)

**Three votes improved a frozen reader.** [Follow the evidence](docs/research/learning-geometry/mean/) from a two-token lookup to a matched-budget oracle. [Try the interactive lesson](https://www.raulv.dev/KAM/mean.html) to see what comparing memories can erase.

**Whose prediction gets better?** [Move one feature](https://www.raulv.dev/KAM/roles.html) and watch the correct answer lose probability while an entropy score stays flat. [Two proofs and a controlled experiment](docs/research/learning-geometry/symmetry/) explain why the familiar example can benefit more than the new one.

**A memory can score better for the wrong reason.** [Follow an error through training](docs/research/learning-geometry/partners/). Including a group of examples helped the model match familiar errors. Across six starts the effect on new predictions remained uncertain.

**Can entropy pick the better memory?** [Move one slider](https://www.raulv.dev/KAM/width.html) to reverse the ranking of two ways to pair four forecast errors. The predictions stay fixed. [Worked example and proof](docs/research/learning-geometry/width/entropy/)

**How useful is the previous token?** [Change one attention head](https://www.raulv.dev/KAM/lag.html). Removing the preference after training cost about twice the gain from training with it. Only Web cleared the improvement threshold. [Results, code and proofs](docs/research/learning-geometry/order/)

**Can a late correction catch an early start?** [Give the model the answers](https://www.raulv.dev/KAM/bias.html) or [match two continuations](https://www.raulv.dev/KAM/assignment.html). Even a perfect choice of one fixed token table left a gap on Web. The result changed on smaller panels. [Derivation and limits](docs/research/learning-geometry/axis/calibration/)

**A small pretraining improvement shared by both heads.** [Starting with token frequencies](docs/research/learning-geometry/axis/frequency.md) lowered Web token perplexity from 276.6 to 228.5 for dot attention. The nonlinear head gained about as much. Six starts on previously examined text.

**What changes inside a model as it learns?** [Watch the states line up and spread apart](https://www.raulv.dev/KAM/axis.html). A last-token lookup recovered nearly all the measured benefit of one changing coordinate. [Plot, controls and proofs](docs/research/learning-geometry/axis/README.md)

**Can a weaker predictor help a stronger one?** [Try two trust decisions](https://www.raulv.dev/KAM/trust.html). A small neural reader improved a count-based forecast on two new sites. The extra value of entropy was clear on only one. [Evidence and Lean proofs](docs/research/learning-geometry/trust/README.md)

**What if a prompt ends inside a token?** [Move the boundary in a worked example](https://www.raulv.dev/KAM/bytes.html). On three short-text panels, allowing unfinished tokens more than doubled dot-model next-byte accuracy. A five-byte count model still led. [Results, code and Lean proofs](docs/research/learning-geometry/bytes/README.md)

**Can every decision stay the same while log loss improves?** [Change the noise in a binary forecast](https://www.raulv.dev/KAM/confidence.html). A [Lean proof](docs/research/learning-geometry/calibration/README.md) gives the conditions. In a copy task, a small gain from correntropy faded when both readers could calibrate.

**What do two bends buy?** [Move the knot in a four-key example](https://www.raulv.dev/KAM/attention-splines.html). One adjustable bend captures at most 57.4% of the squared local signal in this example. Two recover it all. On fresh text, the tested single-bend controller failed to improve reliably on dot attention. [Proof and measurements](docs/research/learning-geometry/attention-shape/splines.md).

**Can a head change its mind without changing its top choice?** [Move the weights](https://www.raulv.dev/KAM/attention-shape.html) and [try the four-key counterexample](https://www.raulv.dev/KAM/attention-dose.html). A learned bend changed how attention was distributed. Plain dot attention still gave the lowest mean loss on two new publishers. [See the measurements and math](docs/research/learning-geometry/attention-shape/README.md).

**What does a decoder learn from a repeat?** [Move the gate](https://www.raulv.dev/KAM/results.html#neural-counts) or [inspect all 27 fits](docs/research/learning-geometry/neural-counts/README.md). A logarithmic memory reduced software documentation perplexity from 75.60 to 60.47 in a small pilot.

**How expensive is one wrong space?** [Try the repetition experiment](https://www.raulv.dev/KAM/results.html#exit-cost). The [memory reader](docs/research/learning-geometry/exit-cost/) improved on documentation and missed its cross-source criterion.

**Do ranking loops hurt prediction?** [Change one comparison](https://www.raulv.dev/KAM/results.html#cycle-geometry) and see why a common inconsistency had a small effect across [262,592 forecasts](docs/research/learning-geometry/cycles/).

**Can identical predictions teach different lessons?** [Move the slider](https://www.raulv.dev/KAM/results.html#conditional-trust) to change the gradient ninefold at fixed loss. In [21 small training runs](docs/research/learning-geometry/conditional-trust/), the spline bent but did not reliably outperform an affine query.

**Can good rankings make bad predictions?** A frozen decoder identified likely repeats but lost to counting on manual pages. Adjusting its confidence on 32 separate files reversed the average comparison. [Try the worked example](https://www.raulv.dev/KAM/results.html#reuse-calibration) · [See all 117,900 predictions summarized](docs/research/learning-geometry/reuse-calibration/README.md)

**One rule traveled to a new genre.** On 40,640 next tokens in [historical messages to Congress](docs/research/learning-geometry/historical/README.md), a frozen lookup lowered perplexity from 17.101 to 16.770. It also beat a one-token vote and a rotated match. [See how the rule works](https://www.raulv.dev/KAM/results.html#historical).

**Can a lookup pass a test the model never learned?** In a [four-edit test](https://www.raulv.dev/KAM/binding.html), a fixed lookup passed every case with an untrained decoder. The bare decoder never got all four right. On real text, [most of the log-loss gain](docs/research/learning-geometry/responsibility/README.md) came from using the lookup at prediction time. [Two-token counts](docs/research/learning-geometry/packed/README.md) beat both neural systems within their saved FP32 weight budget on these opened panels. Adding the [same lookup to counts](docs/research/learning-geometry/countread/README.md) brought perplexity down to **18.13 on Web and 21.86 on JOSS**.

**Two memory decisions transferred.** [Blending short and long matches](docs/research/learning-geometry/publisher/README.md) cut token perplexity from 36.795 to 35.652 on 227 new software papers. [Learning how much to copy](docs/research/learning-geometry/host/README.md) lowered average loss on 920 of 960 new website families. [Joint pretraining](docs/research/BENCHMARKS.md#did-the-nonlinear-query-improve-pretraining) still favors dot in these small byte models.

**Can a model learn the right rule and still change its mind?** Multiply one input by four and divide the other by four. The correct probability stays at 40%. The trained query moved from 39% to 57%. [Try it yourself](https://www.raulv.dev/KAM/query-scale.html) · [See how the training data reveal the axes](docs/research/learning-geometry/orientation/ORIENTATION.md) · [Read the text results](docs/research/BENCHMARKS.md#when-does-a-better-memory-improve-the-next-word)

**Does a better prediction make a better teacher?** A fixed average of two memory gates won all six planned comparisons on 85 new lessons. In a separate training test, its students lost to self-distillation on three earlier panels. [Follow the research branches](https://www.raulv.dev/KAM/results.html#forecast-branches) · [Watch the 36-second film](https://www.raulv.dev/KAM/results.html#forecast-film) · [Try the geometry](https://www.raulv.dev/KAM/forecast-geometry.html) · [See the six tests](docs/research/FORECAST_BLEND.md)

**What should the gate see?** Two simple measures of the votes improved prediction on 84 new articles. Halfway between the two gates worked even better in a secondary test. [See the five comparisons](docs/research/GATE_CUES.md) · [Locate the best blend mathematically](docs/research/CUE_OPTIMUM.md) · [Try the interactive example](https://www.raulv.dev/KAM/cue-bound.html) · [Watch the 32-second film](https://www.raulv.dev/KAM/cue-bound.html#film)

**What does a word teach a memory gate?** On 65 new essays, changing the gate alone hurt prediction. Changing the copy votes alone also hurt. Changing both together helped. [Follow the experiment](docs/research/MATCHED_GATES.md) · [Move the two predictors](https://www.raulv.dev/KAM/overlap.html) · [Watch the 40-second film](https://www.raulv.dev/KAM/media/component-overlap.mp4) · [Research tree](docs/research/RESEARCH_TREE.md)

**What changed during learning?** We replayed four checkpoints and removed the effect of six weights on the gate’s inputs. Most of the learned gate’s catch-up appeared in the first 32 updates. [Follow the learning curves](https://www.raulv.dev/KAM/results.html#gate-learning) · [Review the controlled comparison](docs/research/GATE_LEARNING.md)

[Research specification](Kernel_Adaptive_Memory_Research_Specification.pdf) · [Latest learning-dynamics results](reports/learning_dynamics_dec02/HANDOFF.md) · [Dataset portfolio](docs/research/DATASET_PORTFOLIO.md) · [Citation](CITATION.cff)

[Learning the Geometry of Retrieval](docs/research/LEARNING_THE_GEOMETRY_OF_RETRIEVAL.md) · [Working manuscript](reports/learning_geometry_dec03/MANUSCRIPT.md) · [Verified evidence and claim boundaries](reports/learning_geometry_dec03/EVIDENCE_SYNTHESIS.md) · [Research handoff](reports/learning_geometry_dec03/HANDOFF.md) · [Worked course chapter](https://www.raulv.dev/KAM/retrieval-geometry.html) · [Interactive checkpoint geometry](https://www.raulv.dev/KAM/three-factor-geometry.html#english-checkpoint-geometry)

The current research studies how retrieval scores become useful writes. A radial score can preserve every ranking and still write a vector outside the exact same-key dot region. On three trained KAM checkpoints, a fresh early-head intervention finds a real local write difference and excludes a practical +0.10-logit benefit on the held generated task. Separate matched-training experiments ask which query–key comparisons a learner needs to identify the right ordering on new pairs. [Fixed-key reach theorem](scripts/replay_inputs/fixed_key_functional_reach/RESULT.md) · [Held trained-head result](scripts/replay_inputs/early_radial_write/RESULT.md) · [Matched observations](scripts/replay_inputs/retrieval_pair_coverage/CPU_RESULT.md)

In the frozen full Flash reader, direct table evidence has a reproducible effect in blocks 9–12 on fresh WikiSQL families. Keeping those four blocks recovers part of the effect. A separate worked example shows how attention can change what reaches the reader while the same four tokens stay selected. [Held WikiSQL figure and controls](docs/research/WIKISQL_HELD_HALF_BAND.md) · [Interactive shortlist example](https://www.raulv.dev/KAM/results.html#shortlist-weight-lab)

On 96 fresh Natural Questions articles, transplanting the annotated witness states after block 16 moves the answer likelihood by **+0.790 [0.595, 0.986] nats per token**. Both matched architecture contrasts are inconclusive. This follows a development intervention in which swapping the last question token carried little of the evidence response. [Fresh result and figure](https://www.raulv.dev/KAM/results.html#nq-fresh-source-span) · [Paired method and uncertainty](scripts/replay_inputs/nq_source_span_confirm/RESULT.md)

Untouched Llama passes the same witness-transport test on those articles at **+0.829 [0.624, 1.033] nats per token**. The fitted adapters' contributions relative to pretrained Llama remain unresolved. [Pretrained control and figure](https://www.raulv.dev/KAM/results.html#nq-base-source-span)

## See how the method works

[<img src="docs/demo/media/attention-preview.gif" width="540" alt="The query moves between four keys while their attention weights change.">](https://www.raulv.dev/KAM/radial.html#geometry-lab)

Move the query, narrow the bandwidth, or change the learned metric in the [attention demo](https://www.raulv.dev/KAM/radial.html#geometry-lab). The [revision lookup demo](https://www.raulv.dev/KAM/revision.html#revision-lab) lets you move a release cutoff and see which version was available that day. The [method guide](docs/research/METHOD.md) explains both memory reads and connects the diagram to the implementation.

The [alias ranking lab](https://www.raulv.dev/KAM/attention.html#alias-ranking) shows why swapping names in a separate legend can change the right record while leaving first-layer record scores unchanged. The [address experiment](scripts/replay_inputs/contextual_operand_access/README.md) measures what happens when the correct record positions reach the reader.

## Follow the research tree

[![The KAM research tree traces representation, evidence use, learning and changing facts.](docs/demo/research-tree.png)](docs/research/RESEARCH_TREE.md)

[Explore the four branches](docs/research/RESEARCH_TREE.md) · [Watch the 32-second information experiment](https://www.raulv.dev/KAM/media/evidence-direction.mp4) · [Change the answer probabilities](https://www.raulv.dev/KAM/balanced-channel.html) · [Rotate the optimizer coordinates](https://www.raulv.dev/KAM/fisher-coordinates.html)

**From information theory to a better forecast.** A copier can be good at predicting whether a word is in memory while another reader is better at choosing the word. Separating those decisions reduced perplexity to **26.603** on a new publisher, compared with 28.174 and 27.509 for the original readers. The improvement survived all three seeds. The choice of optimizer made much less difference. [See the independent test](docs/research/SPLIT_CONFIRM.md) · [Explore the layers](https://www.raulv.dev/KAM/receiver-rewrite.html)

**Can the model tell when to trust its memory?** A reader using the shape of its own predictions reduced perplexity from 22.646 to **21.681** on 63 articles from a separate publisher. Hits improved and misses got worse. Teaching the decoder the same binary decision gave no reliable standalone gain. [Test the probability triangle](https://www.raulv.dev/KAM/entropy.html) · [Reverse a clue](https://www.raulv.dev/KAM/clue.html) · [Read the evidence](docs/research/MEMBERSHIP_CONFIRM.md) · [See the training gradients](docs/research/NATIVE_CREDIT.md)

## Research at a glance

| Area | Question | Evidence |
| --- | --- | --- |
| Retrieval geometry | Which query-dependent comparisons can a frozen representation express and learn? | [Shared capacity](scripts/replay_inputs/mashqa_raw_joint_certificate/README.md) · [Matched fits](scripts/replay_inputs/mashqa_native_direction_capacity/README.md) · [Course](https://www.raulv.dev/KAM/retrieval-geometry.html#score-fields) |
| Attention probabilities and writes | Can identical rankings hide a probability change, and does that change reach the value read? | [Exact radial rank](scripts/replay_inputs/radial_probability_width/RESULT.md) · [Fixed-key optimum](scripts/replay_inputs/antipodal_attention_fit/README.md) · [Course lab](https://www.raulv.dev/KAM/radial.html#value-read) |
| Training geometry | When does changing the observed rivals change the ranking after fitting? | [IM-TQA fit directions](scripts/replay_inputs/imtqa_fit_directions/RESULT.md) · [Exact curvature experiment](scripts/replay_inputs/rival_curvature_transfer/RESULT.md) · [Interactive derivation](https://www.raulv.dev/KAM/retrieval-geometry.html#curvature-and-rivals) |
| Robust supervision | How many wrong training comparisons can a held sign tolerate? | [Exact cut threshold](scripts/replay_inputs/robust_sign_cut_lean/README.md) · [Matched noisy fits](scripts/replay_inputs/noisy_rank_one_learning/README.md) · [Exact spectral recovery](scripts/replay_inputs/spectral_sign_recovery_lean/README.md) · [Worked example](https://www.raulv.dev/KAM/retrieval-geometry.html#observation-links) |
| Mechanistic interpretation | Which paths can carry evidence to a prediction? | [Local key/value interaction](scripts/replay_inputs/attention_kv_interaction_lean/README.md) · [Causal reachability](scripts/replay_inputs/layerwise_causal_support_lean/README.md) · [Limits of mask interventions](scripts/replay_inputs/relay_intervention_identifiability_lean/README.md) · [Measured donor midpoint](scripts/replay_inputs/menu_weighted_midpoint_assessment/RESULT.md) · [Transport and matched coupling](scripts/replay_inputs/residual_chord_coupling_lean/README.md) |
| Attention and memory | How do radial context attention and persistent learned supports behave under matched controls? | [Implementation](kam/) and [experimental guide](EXPERIMENTS.md) |
| Pretrained adapters | How do KAM and dot retain benchmark scores under matched training and KL? | [SmolLM2 and Llama 3](docs/research/GENERAL_BENCHMARKS_FACTORIAL.md) · [Timing and fidelity checks](docs/research/GENERAL_BENCHMARKS_DIAGNOSTICS.md) |
| Learned context state | Does reconstructing a full-context state improve next-token prediction? | [Fresh web and temporal scores](scripts/replay_inputs/learned_projection/RESULT.md) · [Classic benchmark probes](scripts/replay_inputs/learned_projection/RESULT.md#comparable-classic-capability-probes) · [Visual comparison](https://www.raulv.dev/KAM/research-archive.html#learned-state-projection) |
| Complementary retrieval | Do geometric candidates improve ordinary prediction alongside lexical copying? | [Fresh transfer and bounded-write proof](scripts/replay_inputs/complementary_fusion/RESULT.md) · [Course figure and interactive example](https://www.raulv.dev/KAM/research-archive.html#complementary-candidate-fusion) |
| Joint token memory | Does geometric retrieval improve ordinary training from initialization? | [Matched loss, recovery and Lean](scripts/replay_inputs/joint_token_memory/RESULT.md) · [Worked course plots](https://www.raulv.dev/KAM/research-archive.html#joint-token-memory) |
| Persistent revision state | Can the model retrieve the latest value when its query stays fixed? | [Signed-data checks](docs/research/LEARNING_DYNAMICS.md#ld06ld12-e032--verify-the-bounded-revision-codec-on-signed-fit-and-development-inputs) · [Exact lookup timing](docs/research/figures/bounded-lookup.png) · [Unseen keys and abstention](docs/research/LEARNING_DYNAMICS.md#ld06ld12-e037--check-whether-identity-verification-avoids-false-presence) |
| Mathematical evaluation | How do answer requirements and competing context change the measured scores? | [Full MATH-500](docs/research/FULL_MATH500.md) · [GSM8K grading intervention](docs/research/GSM8K_FORMAT_EFFECTS.md) · [TabMWP table noise](docs/research/TABMWP_ARCHIVE_NOISE.md) |
| Multi-hop retrieval | Can a one-pass pair scorer distinguish useful title mentions from linked distractors? | [HotpotQA study](reports/nonlinear_retrieval_natural/SUPPORT_LINKS.md) · [Matched MuSiQue adapter study](docs/research/PRETRAINED_ENDPOINT_CHOICE.md) |
| Retrieval systems | How do corpus retrieval and serving choices affect latency and evidence recall? | [Corpus and serving findings](docs/research/RESULTS.md#corpus-retrieval-and-serving) |
| Training systems | Can a faster expert backward preserve the original optimization trajectory? | [Two-GPU exactness](scripts/replay_inputs/expert_fixed_order_backward/README.md) · [1,024-update widened-dot timing](scripts/replay_inputs/expert_fixed_order_long/README.md) |
| Revision memory | Can a router resolve ambiguous aliases and abstain on unseen identities? | [Revision-memory findings](docs/research/RESULTS.md#revision-memory) |

The [dataset breadth and temporal memory report](reports/nonlinear_retrieval_natural/DATASET_BREADTH_2026-11-26.md) compares frozen transfer across domains, archived revisions, controlled noise, and the KAM decoder’s length generalization.

The [November 30 research handoff](reports/evidence_sufficiency_nov30/HANDOFF.md) covers native answerability, full WikiText perplexity, scientific stance, transcript evidence, GPU comparisons, and the Lean assumptions behind those measurements. The [matched Llama scorecard](docs/research/BENCHMARKS.md#matched-llama-3-benchmark-results) groups coding, science, mathematics, knowledge, and language-modeling metrics for the same checkpoint family. The [learning-dynamics tracker](docs/research/LEARNING_DYNAMICS.md) records the paired studies of training, transfer and support use.

The [November 29 research handoff](reports/evidence_loss_nov29/HANDOFF.md) covers matched Flash and protected evidence supervision, natural transfer, GPU fidelity and latency, and machine-checked representation and routing results.

The [matched response-window comparison](docs/research/RESPONSE_WINDOW_WIDTH_AND_LANGUAGE.md#completed-matched-hpg-results) plots native MuSiQue exact match, first-token latency, and held-out PG-19 perplexity for four readers. The [worked Lean examples](docs/research/LEAN_READER_GUIDE.md) explain which representation, routing and convergence properties are proved and what assumptions they use.

The [November 27 research handoff](reports/nonlinear_retrieval_natural/OVERNIGHT_2026-11-27.md) covers conditioned HotpotQA search, natural MuSiQue routing, temporal cutoff reliability, and matched training and inference benchmarks on three HPG GPU types.

The open-corpus HotpotQA and MuSiQue studies use frozen encoders and readers with separate retrieval heads. The matched MuSiQue adapter study runs the KAM and dot Llama checkpoints directly on supplied candidate passages. [Decoding efficiency on HPG](docs/research/MATH_DECODING_DIAGNOSTICS.md)

[![Across longer synthetic histories, radial attention retains more exact joint accuracy when the model omits absolute positions.](reports/nonlinear_retrieval_natural/figures/bitemporal_length_scaling.svg)](reports/nonlinear_retrieval_natural/BITEMPORAL_MODEL.md#position-and-scoring-geometry)

## Quick start

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_attention.py tests/test_data.py tests/test_model.py
kam-train --task copy --model kam --steps 1000 --output outputs/copy_kam
```

For a matched baseline, repeat the command with `--model dot-transformer --output outputs/copy_dot`. Each run writes its checkpoint and validation metrics under the output directory. See the [original experiment guide](https://github.com/Jibby2k1/KAM/blob/5de33fe54c10b248c5de54b40a11e09115c06493/README.md) for model variants, additional tasks, and Phase IV–VI records.

## Repository map

| Path | Contents |
| --- | --- |
| [`kam/`](kam/) | Model, training, and benchmark code |
| [`configs/`](configs/) | Experiment and benchmark settings |
| [`scripts/`](scripts/) and [`slurm/`](slurm/) | Data preparation, analysis, and cluster jobs |
| [`reports/`](reports/) and [`results/`](results/) | Research reports and machine-readable evidence |
| [`tests/`](tests/) | Implementation and regression checks |

The HotpotQA study links its fixed split and per-question evaluations. Start with its [reproduction instructions](reports/nonlinear_retrieval_natural/SUPPORT_LINKS.md#reproduction) to audit the reported metrics or run the GPU experiment.
