# KAM learning dynamics

The November 30 learning-dynamics plan starts here after the [verified aligned-prefill milestone](GOVREPORT_ALIGNED_PREFILL.md#exact-scoring-on-the-32-reserved-reports). The aim is to measure when useful computations form, what the persistent bank contributes, and whether its geometry changes learning efficiency at matched exposure.

## LD00 · Baseline and instrumentation audit

Repository revision [f58e9bb3](https://github.com/Jibby2k1/KAM/tree/f58e9bb3) contains three materially different systems.

| System | Implemented operators | Scope for this program |
|---|---|---|
| [KAMSequenceModel](../../kam/model.py) | Pre-normalized context, optional radial or dot support attention, then a residual FFN. Optional support weights enter the task readout. | Legacy experiments and geometry controls. The contextual and support score families can differ. |
| [ModernDecoder and SparseSeparableMemory](../../kam/transformer/decoder.py) | Pre-norm causal multihead dot attention and SwiGLU. An optional hard top-four bank is inserted after each complete decoder block. | First shared training and diagnostic suite. The reference uses dot lookup on the unprojected block output and vector experts. |
| [Frozen Llama residual adapters](../../scripts/kam_pretrained_adapters.py) | Fixed keys with learned values in KAM, versus causal read of prompt tokens in dot. Each inserts a zero-initialized residual output projection at four layers. | Most benchmark rows describe this family. The small decoder has a different memory parameterization. |

For the selected decoder, the context and FFN residuals produce a vector h. Its dot products against the layer's keys select four rows. Take softmax over those scores, weigh the selected values and add the global vector. Multiply that result by tanh(g) before adding it to h. The keys start at unit norm. Learned keys can move under optimization. The code stores keys as parameters in both geometries and disables their gradients for the fixed bank. The global vector and scalar gate are trainable. The gate starts at zero, making the memory decoder match the shared initial backbone. The support parameters persist across requests, and ordinary forward leaves them fixed. [Memory, routing and gate code](../../kam/memory/sparse_kam.py)

The earlier 10-row TinyStories pilot passed its checkpoint instrumentation and freeze audit. The planned 60-row main study remains distinct. Existing tests exercise event ordering, fixed-key hashes, matched initial state and report generation. The behavioral atlas and native fixed-bank ablations supply additional reference measurements, including causal effects of value reassignment. The new work reuses the parameter recorder. [TinyStories pilot evidence](../../reports/phase6/parameter_dynamics_v1/pilot/PARAMETER_DYNAMICS_REPORT.md) · [Existing recorder](../../kam/phase6/parameter_trace.py) · [Llama within-bank ablations](FIXED_MEMORY_SUPPORT_ABLATION.md#matched-value-and-weight-interventions)

| Registry ID | Current identity | Use |
|---|---|---|
| T0 | ModernDecoder without any bank | Exact shared backbone control |
| T1 | Same decoder with a wider SwiGLU feed-forward and no bank | Stored-parameter control, with a 0.5% tolerance |
| K0 | ModernDecoder with fixed random keys, four selected vector experts, scalar zero gate | Isolate value learning and learned block representations |
| K1 | K0 with the same initial keys trainable | Isolate geometry learning with matching dictionary size and initialization |
| T2–T4, K2–K3 | Existing radial and nonlinear research components need mapping to the selected shell | Prior geometry results remain distinct from this setup |
| T5 | T1 serves as the initial widened-MLP control | A matched extra residual MLP and compute-targeted controls remain open |
| K4 | Prior online systems and typed memory experiments | Require an episode reset and update contract for comparison |

The first smoke tests compare forward logits, all gradients and the first optimizer update with routing summaries enabled and disabled. Save and reload the checkpoint, then check the next loss and update against an uninterrupted run. At a zero gate, the trainable support rows have zero direct gradient. Measure gate gradients and next-step expert gradients separately. Host-side summaries run only when requested by model forward. Direct calls to the route method retain summaries by default. [Route implementation](../../kam/memory/sparse_kam.py) · [Unit fixtures](../../tests/test_learning_dynamics_instrumentation.py) · [Checkpoint smoke runner](../../scripts/kam_learning_dynamics_markov.py)

## LD04-E001 · Statistical induction screen

Generate each episode from an independently sampled 8-state Markov chain with a symmetric Dirichlet prior per transition row. The initial state is uniform. Fit next-token predictions from 64 visible symbols under concentration 0.5. The posterior predictive is the row of prior pseudo-counts plus observed transition counts through the current symbol, normalized over successors. Compute it from the prefix alone. Report uniform, Laplace unigram, Laplace bigram and the true-prior posterior alongside the model. Fit batches and each validation, test and prior-shift cohort use separate deterministic streams and unique generating matrices. [Generator and posterior](../../kam/data/markov_induction.py) · [Analytical and leakage fixtures](../../tests/test_markov_induction.py)

Run three paired fit seeds and four arms. Each uses 1,024 AdamW updates, batch 32 and 2,097,152 targets, with the same learning rate and sample order. The two KAM arms have identical initial state. Retain 30 early and later checkpoints, including optimizer and random states, in HPG storage. Record training throughput, diagnostic time, peak memory, total and active parameter accounting, early gradients, support mass and visitation and validation behavior. Keep FP32 and the GPU family fixed. Training FLOPs are a separate matching dimension.

The primary comparison is K1 versus T1 on mean predictive KL from the true-prior oracle at the last position of 64 observed tokens. Require a **0.01-nat reduction**, upper paired interval below zero and favorable direction in at least two seeds. Secondary comparisons vary context from 8 to 128 and concentration from 0.1 to 2, and report sampled NLL and accuracy. Context 128 exceeds the fit width. Resample paired episodes, and report each fit seed separately. A different learned inference algorithm or a learning phase needs causal interventions and confirmation. [Runner](../../scripts/kam_learning_dynamics_markov.py) · [HPG wrapper](../../slurm/learning_dynamics_markov.sbatch)

## Research tracker

| ID | Status | Current evidence or decision |
|---|---|---|
| LD00 | Passed | Repository inventory, CPU fixtures, RTX model/optimizer reload and observation parity passed for LD04. |
| LD01 | Native fit complete | The frozen Llama adapters both reduced held-out loss. Dot reduced it more on all three archived streams. |
| LD02 | First panel complete | Representation spectral expansion was shared by KAM and the identical decoder. |
| LD03 | Coverage and reversal controls complete | Broader unordered-pair coverage restored delayed generalization. Reversal exposure improved reliability at high coverage. |
| LD04 | Conditional length transfer passed | Randomized training origins improved transfer. Moving only the position origin recovered exact-count behavior at 256 for both readers. |
| LD05 | Span audit complete | The optimal rank-three reference retains 74–94% of linear-map energy. The active KAM value span retains 15–23%. The learning trajectory remains open. |
| LD06 | Rank and causal checks complete | A matched local linear map recovered the diagnostic gap. Rank eight passed the 512-token loss guardrail. |
| LD07 | First intervention complete | Open and centered gates restored first-step learning. Neither reached the matched proficiency threshold. |
| LD08 | Exact small probe complete | Held-out perturbations along predictive-Fisher directions exceeded those along covariance directions in both readers. |
| LD09 | One-step comparison complete | The estimated late KAM protection was below threshold, with an interval spanning zero. |
| LD10 | Local diagnostic complete | Validated Hessian and generalized Gauss–Newton actions at initialization and after fitting. |
| LD11 | First intervention complete | Preserving inputs and labeled absolute phases isolated the length of supervised history. The 256-token gate missed. |
| LD12 | Natural-update comparison in preparation | Synthetic online and offline controls are complete. The next test starts with the verified archive pilot and screens a separate transfer source. |
| LD13 | Two full corpora and standard suites complete | Linear and eight-position dot passed on both corpora. SiLU passed HellaSwag and missed the joint five-task gate. |

| Experiment | Run identity | Decision |
|---|---|---|
| LD00-E001 | Local CPU and HPG 53579047 | Six unit fixtures and GPU exact training/checkpoint controls passed. |
| LD04-E001 | HPG 53579048 and 53579056 | Twelve complete traces. Continue to causal support and gate tests. |
| LD02/LD06-E001 | HPG 53580807 and 53580808 | Complete. Turning off attention had a large effect and turning off memory missed the causal utility gate. |
| LD07-E002 | HPG 53581517 and 53581518 | Completed. Early gradient access changed measured capability by less than the practical threshold. |
| LD04-E002 | HPG 53582093 and 53582094 | Completed. Count response fell outside the training context window. |
| LD01/LD06-E002 | HPG 53582769, 53582770 and 53582771 | Complete. Both readers gained proficiency. Dot improved more on each of the three held-out streams. |
| LD04-E003 | HPG 53583373 and 53583374 | Complete. Both readers improved from exact posterior training and missed the 128-token advancement gate. |
| LD08-E001 | HPG 53583941 and 53583942 | Complete. The held-out Fisher sensitivity comparison passed. |
| LD06-E003 | HPG 53584418 and 53584419 | Complete. Last-layer reassignment missed the practical gate. Early layers were more sensitive. |
| LD04-E004 | HPG 53585174 and 53585175 | Complete. A common phase shift at 64 tokens raised KL and final-phase alignment missed the transfer gate. |
| LD04-E005 | HPG 53585825 and 53585826 | Complete. Randomized offsets passed both primary gates. Rotary transfer missed. |
| LD06-E004 | HPG 53586243 | Complete. A 32-position limit did not erase half the gap on the natural domains. |
| LD04/LD11-E001 | HPG 53587045 and 53587046 | Complete. Longer supervision improved 128 tokens; both 256-token gates missed. |
| LD09-E001 | HPG 53587105, 53587106 and 53587107 | Complete. One-step interference advantage missed the practical and interval gates. |
| LD06-E005 | HPG 53587569, 53587570 and 53587571 | Complete. Both local controls passed. |
| LD03-E001 | HPG 53587987, 53587988 and 53587989 | All three reference runs passed. |
| LD04-E006 | HPG 53588333 | Complete. The position-only rescue passed in both readers. |
| LD12-E001 | HPG 53589223 and 53589295 | Complete. Prefix-only mixture met its change and retention gates. |
| LD03-E002 | HPG 53589254–53589256 and 53590268–53590269 | Complete. All nine fits memorized the training set, and all missed the held-out threshold. |
| LD13-E001 | HPG 53590342, 53590344, 53590346–53590349 and 53593591 | Five standard scores and both corpora complete. Eight-position dot passed both perplexity gates. |
| LD05/LD06-E006 | HPG 53590966–53590968 | All linear and hybrid fits passed gap recovery. Both banks missed the causal utility threshold. |
| LD13-E002 | HPG 53591500, 53591501 and 53593592 | Exact generated-index path passed on both devices. No practical prefill speedup. |
| LD03-E003 | HPG 53592464–53592466 | All 18 complete. Increasing coverage passed the strict held-out criterion. |
| LD12-E002 | HPG 53592485–53592486 and 53593126–53593127 | All fits complete after CPU write retry. Bank versus frozen 128-token gate passed. |
| LD12-E003 | HPG 53593590 | Complete. The compact CPU state passed numerical and timing criteria. |
| LD13-E003 | HPG 53593991–53593993 | Full HellaSwag complete. SiLU passed the paired two-point guardrail. |
| LD13-E004 | HPG 53594472 and 53594473 | Linear passed the complete 8K perplexity gate on both corpora. |
| LD05-E007 | HPG 53595191 and 53595192 | Optimal-rank threshold failed. Fitted value spans retained only 15–23% of linear-map energy. |
| LD12-E004 | HPG 53595500 and 53595501 | Equal-budget bank missed at 128. The secondary result motivates a fresh longer-context score. |
| LD06-E007 | HPG 53596028 and 53596029 | Rank eight passed. Rank three missed the 512-token quality margin. |
| LD12-E005 | HPG 53596480 and 53596481 | The aligned 256-token result replicated. The native-coordinate comparison reversed. |
| LD13-E005 | HPG 53596807 and 53596808 | Rank eight passed the full 8K quality margin on both corpora. |
| LD13-E006 | HPG 53597714 and 53597715 | Both devices complete. Paired full-model prefill changed by under 0.1%. |
| LD06-E008 | HPG 53599171 and 53599172 | Activation weighting helped prose and missed the paired Python quality gate. |
| LD13-E007 | HPG 53599761–53599763 | All five complete. Linear passed four individual dot margins and missed the joint margin at HumanEval. |
| LD10-E001 | Local CPU, HPG-trained snapshots | All 18 finite-difference checks passed. Late leading Hessian values are close for K1 and the shared-backbone control. |

## LD02/LD06-E001 · Shared geometric and causal diagnostics

Reuse exact snapshots from steps 0, 4, 16, 64, 256 and 1,024. A new fixed draw supplies 256 validation matrices for the constant-value comparator and 512 test matrices independent of the fitted and previously evaluated matrices. Record centered covariance spectra, effective rank, participation ratio and linear CKA to initialization before and after each implemented memory read. Use the same episodes and observed positions 8, 16, 32 and 64 in every arm. Distinguish this centered covariance measure from the earlier key singular-value metrics.

At the final context position, measure the strongest route's conditional mutual information with the unique oracle-leading successor given current symbol. Use within-symbol permutations to estimate the finite-panel baseline. This is a descriptive association with a candidate learned feature. Functional tests turn off each residual gate separately and together, rotate learned value addresses by a fixed permutation, or replace all values with the development-set mean weighted read. The global vector remains in place for value controls. Disable contextual attention independently in each architecture to check dependence on earlier tokens. The interventions leave fitted parameters and test identities fixed. The primary causal readout requires **at least 0.01 nats higher** predictive KL with both K1 gates off at step 1,024, lower paired interval above zero and positive direction in at least two seeds. [Diagnostic evaluator](../../scripts/audit_kam_markov_support_dynamics.py)

## Observability passed and first acquisition curves

The RTX PRO 6000 smoke on PyTorch 2.8 verified bitwise initial logits for T0, K0 and K1. Enabling summaries left the logits, gradients and update unchanged. Reloading model, optimizer and random state reproduced the next loss and parameter update in all four arms. Both memory gates had nonzero first gradients while expert gradients were exactly zero. Experts in both layers received nonzero gradients on the second step. The two KAM variants used 63,538 stored parameters versus 63,428 in T1 and 57,296 in T0. [Smoke and training records](../../results/general_benchmarks_evidence_loss/ld-markov-trajectory-summary.json) · [Checkpoint jobs](../../results/general_benchmarks_evidence_loss/ld-markov-trajectory-scheduling.txt)

| Primary prior | Unchanged T0 KL | Wider T1 KL | Fixed keys K0 KL | Learned keys K1 KL | Laplace bigram KL |
|---|---:|---:|---:|---:|---:|
| 8 tokens | 0.02106 | 0.02099 | 0.02106 | 0.02104 | 0.01310 |
| 16 tokens | 0.03322 | 0.03323 | 0.03322 | 0.03320 | 0.01969 |
| 32 tokens | 0.05116 | 0.05383 | 0.05116 | 0.05117 | 0.02511 |
| 64 tokens | 0.12873 | 0.13293 | 0.12872 | 0.12867 | 0.02153 |
| 128 tokens | 0.26579 | 0.27969 | 0.26579 | 0.26574 | 0.01677 |

All figures are nats from the finite posterior oracle. At the locked 64-token endpoint K1's paired change against T1 was **−0.00426 [−0.00753, −0.00106] nats**, below the 0.01 advancement threshold. K1's change against the identical T0 backbone was **−0.000059 [−0.000099, −0.000019] nats**. The 128-token T1 contrast was larger, and T0 remained within 0.00006 nats of K1 there as well. On the 64-token held-out panel T0, K0 and K1 each reached **32.03%** sampled next-token accuracy and T1 reached **33.33%**. The KL and sampled accuracy evaluate different outcomes.

All 12 validation curves first beat uniform in a sustained way at update **20**, and none reached the Laplace bigram criterion by update 1,024. Measured synchronized training-step totals were **2.79–3.06 s for the decoders** and **4.63–5.18 s for the bank variants** across seeds, excluding evaluation and tracing. A logical multiply-add proxy under a common 3× backward convention was **0.779, 0.855 and 0.823 TFLOPs** for T0, T1 and either KAM arm. This proxy excludes optimizer, normalization, gathers and implementation costs. Peak allocations were 154–157 MiB. The current result points to learned contextual attention as the dominant contributor in the symmetric-prior screen. The independent interventions below test that account directly. [Paired episode intervals, acquisition and resources](../../results/general_benchmarks_evidence_loss/ld-markov-trajectory-summary.json) · [Reproducible analysis](../../scripts/summarize_kam_markov_learning.py)

### Exact local results

Lean checks predictive normalization and the direction of a one-count update to a positive posterior row. It also checks that at zero gate the direct expert-coordinate derivative vanishes while the independent gate derivative can be nonzero. The proofs use the posterior weights as inputs and do not establish the correctness of a sampled kernel, a learned Markov circuit or empirical convergence. [Verified statements](LearningDynamics.lean)

### Independent support and geometry results

On 512 new Markov episodes, the trained K1 predicted 64-token next states at **0.12976** nats from the posterior oracle. At step 1,024, disabling both support gates raised that gap by **0.000049 [−0.000032, +0.000128]** nats, far below the 0.01 threshold. Disabling contextual attention raised it by **0.27401 [0.25753, 0.29030]** nats. Rotating value assignments raised the gap by **0.000056 [−0.000050, +0.000161]**. A constant learned read gave the same practical result.

At the last block, the centered covariance effective rank increased from **6.86 to 16.84** in the learned-bank arm and from **6.86 to 16.84** in the identical decoder without a bank. Linear CKA to initialization fell to **0.61** in both. The second-layer top route had **1.00–1.20 bits** of conditional association with the oracle's leading successor in learned-key KAM, above the within-current-symbol shuffle 95th percentile in all three seeds. Fixed keys also produced this association, at **1.01–1.28 bits**. The held-out ablations indicate that the contextual representation already supplies the useful information in this task. Its route association does not establish substantial behavioral use of the stored values. [Paired causal and representation outcomes](../../results/general_benchmarks_evidence_loss/ld-support-dynamics-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-support-dynamics-scheduling.txt)

## LD07-E002 · Open the gradient path at the same starting function

The basic gate delayed direct expert gradients by one step, and the symmetric-prior screen showed little advantage from the bank. Test a zero gate, a gate initially set to 0.10, and a gate set to 0.10 on the difference between the trainable read and a frozen copy of its initial read. Add T0 on the same seed and draws. The centered read is exactly zero at initialization but its live keys and experts receive gradients. The frozen initial read remains a function of the shared hidden input. Its contribution to the input gradient cancels that of the identical live read at initialization. Verify these identities on the first training batch. The centered arm has the same trainable parameters and a second frozen bank. Report this additional storage and measured compute.

Lock three fresh seeds, 384 validation and 384 independent test matrices, and the same deterministic 64-token batches and AdamW optimizer. At the original 1,024-update budget, compare the centered and zero gates on 64-token KL. Require a reduction of **at least 0.01 nats**, upper paired interval below zero and agreement in two seeds. Also report the uncentered arm, 128-token extrapolation and the fixed 4,096-update endpoint for each arm. The fit continues to the declared endpoint with no holdout-based checkpoint selection. Store 16 restorable checkpoints and record the actual support gradients and GPU time. [Test implementation](../../scripts/kam_markov_gate_initialization.py)

### Centered-gate result

All three HPG seeds passed exact initial prediction equality for the centered, zero-gate and no-bank models. Opening the centered gate restored nonzero first-step key and expert gradients while the copied branch stayed frozen. At step 1,024, it lowered 64-token KL by **0.000081 [0.000009, 0.000153] nats** against the zero gate. The uncentered gate lowered it by **0.000139 [0.000063, 0.000215] nats**. Both changes were much smaller than 0.01 nats.

At 4,096 updates, the 64-token KL gap was **0.03563 centered, 0.03571 zero and 0.03579 without a bank**. At 128 tokens, the centered gate was **0.00121 [0.00072, 0.00172] nats worse** than zero. Restoring early support gradients did not yield a practically better learner on this task. The centered route used 69,780 stored and 63,538 trainable parameters, and its synchronized training-step time was 21.35–26.16 seconds versus 18.84–23.29 for the zero gate. [Paired endpoints and gradient profiles](../../results/general_benchmarks_evidence_loss/ld-gate-initialization-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-gate-initialization-scheduling.txt)

## LD04-E002 · Distinguish exact transition counts from order

Use 256 independently generated held-out source matrices per width, at 64 and 128 tokens. Keep the most recent 16 symbols fixed and compare three paths with the same symbol frequencies. The original path is generated by the chain. The second follows a new Euler traversal of the early directed transition multigraph, preserving every count and the first and last symbols. The third permutes only the early interior symbols, preserving the symbol frequencies while changing transition counts and oracle predictions. Require at least eight changed symbols in each counterfactual and at least 0.02 nats oracle Jensen–Shannon divergence for the count-changing case. This eligibility rule defines a controlled diagnostic subset. [Counterfactual construction](../../kam/data/markov_counterfactuals.py) · [Exact fixtures](../../tests/test_markov_counterfactuals.py)

With the matched saved checkpoints at steps 16, 64, 256 and 1,024, measure whether the predictive distribution changes under the count-preserving control and follows the oracle's componentwise log-odds shift under the count change. Select one candidate retained suffix length on a disjoint development panel by minimum model-to-posterior Jensen–Shannon divergence. Then measure its fit to the original held-out predictions. The chosen window is a descriptive proxy for recency. The predeclared fidelity criteria require an upper interval at or below 0.01 nats for count-preserving changes, mean projected response in [0.75, 1.25] and mean cosine alignment of at least 0.60 for count changes. [Checkpoint evaluator](../../scripts/audit_kam_markov_recency.py)

### Count and order results

Every count-preserving control matched the original posterior exactly. All four readers changed their probabilities under the control. At 64 tokens, learned-key KAM shifted by **0.01695 [0.01512, 0.01893] nats** in mean Jensen–Shannon divergence under a count-preserving reorder. When true counts changed, the mean projection of its response onto the oracle log-score change was **0.565 [0.540, 0.592]**. At 128 tokens the projection fell to **0.225 [0.209, 0.242]** and response cosine to **0.499 [0.471, 0.527]**. The equivalent decoder without a bank produced the same results to three decimals.

At 64 tokens, full context was the closest candidate posterior for all seeds and arms. At 128, the four-token posterior was the closest among the declared candidates in every arm. This is a descriptive fit with a finite candidate set. The held-out interventions show both order sensitivity and an attenuated response to exact earlier counts beyond training width. No arm passed the count-fidelity gate. [Held-out intervals and all checkpoints](../../results/general_benchmarks_evidence_loss/ld-markov-count-order-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-markov-count-order-scheduling.txt) · [Course visual and count lab](https://www.raulv.dev/KAM/evidence.html#learning-dynamics)

## LD01/LD06-E002 · Native Llama adapter learning curves

Return to the Llama 3 8B Instruct architecture used by the general scorecard. Refit the three paired seeds of the 2,162,688-parameter fixed-bank and live dot adapters on the original 1,048,576-target schedule, with learning rate 0.00008, forward KL weight 0.5, and an otherwise unchanged optimizer and training order. Assert original exposure and immutable checkpoint metadata. Observe pre-clip gradient norms, first Adam moments, and parameter norms at 16 ages, including steps 0, 1, 2 and 4. Save model and optimizer state privately at each age. The initial residual projection is zero in both adapters. Track whether zero expert loss gradients persist and separate them from weight decay and accumulated Adam moments.

For each age trace next-token loss, residual magnitude, visit count and weighted support mass on 12 nonoverlapping 512-token validation windows per domain. The domains use archived WikiText, CodeSearchNet Python and synthetic arithmetic streams. Score 128 suffix labels per window. At steps 0 and 256, evaluate a fixed separate test subset from positions at or after token 32,768, beyond the earlier first-32K perplexity sample. Validation and test streams are distinct from fit streams. These windows are an observational measure of domain usage. The test does not identify semantically specialized keys through routing alone. [Original checkpoint selection](MATH_KL_TRANSFER.md) · [Instrumented native fit](../../scripts/audit_kam_llama_learning_dynamics.py)

### Held-out Llama acquisition

| Domain | Untouched NLL | Fitted KAM NLL | Fitted dot NLL | KAM minus dot and paired 95% interval |
|---|---:|---:|---:|---:|
| WikiText | 2.15391 | 2.03457 | 1.97709 | +0.05748 [0.03379, 0.08565] |
| CodeSearchNet Python | 1.40388 | 1.22361 | 1.13088 | +0.09273 [0.04919, 0.13703] |
| Synthetic arithmetic stream | 1.21386 | 0.56911 | 0.40440 | +0.16472 [0.15212, 0.17895] |

All values are nats per target. The paired gap favored dot in all three seeds on each stream. At step one, the residual output map carried the useful loss gradient in both arms. On step two, 251–256 support rows per layer had nonzero loss gradients. By step four, all rows had nonzero first Adam moments. Persistent support-gradient starvation is unlikely under this fit. The last layer's mean pairwise domain-routing JSD grew from 0.3935 to 0.6531 bits. The third layer's dropped from 0.2416 to 0.0581. These statistics measure differences in route frequency across source domains. [Trajectories, endpoints and uncertainty](../../results/general_benchmarks_evidence_loss/ld-llama-trajectories-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-llama-trajectories-scheduling.txt)

## LD04-E003 · Remove label sampling noise at matched exposure

For a known posterior predictive distribution, the expected one-hot next-token cross-entropy equals its soft-target cross-entropy when both condition on the same prefix. Replace individual sampled labels with this exact conditional distribution. Train the identical decoder with and without a learned bank under both objectives across the same three fresh seed streams. Keep width 64, input and context distribution, optimizer, and 4,096 updates fixed. Record the label construction separately from forward and backward time. The soft target supplies synthetic teacher structure that is unavailable for ordinary arbitrary text.

The primary 128-token endpoint requires **at least 0.02 nats lower** KL than the sampled-label arm, a paired upper bound below zero and favorable effects in two of three seeds. Score 64 tokens, the architecture-by-objective contrast, and independent count-preserving and count-changing histories. Extra label supervision is the only intervention. It does not change the prediction head or invoke online updates. [Exact training and diagnostic protocol](../../scripts/kam_markov_posterior_training.py)

### Soft labels recover the fitted width

At 64 tokens, exact posterior supervision reduced mean KL from **0.025881 to 0.000874** nats for K1 and from **0.026039 to 0.001006** for T0. At 128 tokens the paired changes were **−0.01224 [−0.01908, −0.00565]** and **−0.01722 [−0.02478, −0.00982]** nats. Both missed the 0.02 gate. The 128-token count-change response improved from 0.492 to 0.675 for K1 and from 0.494 to 0.719 for T0. The nuisance Jensen–Shannon divergence from reordering without any count change also increased. The 128-token K1–T0 difference after soft-label fitting was +0.00528 nats with mixed seed directions. [All widths, counterfactuals and optimization time](../../results/general_benchmarks_evidence_loss/ld-posterior-supervision-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-posterior-supervision-scheduling.txt)

## LD08-E001 · Predictive directions and activation geometry

Compute exact eight-label logit Jacobians at the last position of block zero, holding earlier hidden positions fixed. Compare the raw logit gradient outer product, its class-centered version, the model-predictive Fisher pullback and centered hidden covariance. Use the same three paired decoder and learned-bank checkpoints at steps 0, 64, 256 and 1,024. Use independent development and test matrix draws of 128 episodes at each context width. Verify the shift invariance of centered AGOP and predictive Fisher by adding a common logit gradient.

Find four leading directions for each matrix on development data. On the held-out episodes apply positive and negative matched perturbations along each direction, with scale set to 1% and 5% of median development feature norm. Include random orthonormal directions and the four bottom Fisher directions. The primary comparison requires the final 64-token learned-bank top-Fisher directions to induce at least **1.25 times** as much predictive KL as top covariance directions at 1%, with a paired lower bound above 1. Compare the observed response with the local quadratic Fisher prediction. The experiment compares local sensitivity in a fixed coordinate system. It does not treat the sensitivity directions as a training intervention. [Exact Jacobian and held-out perturbation probe](../../scripts/audit_kam_markov_fisher.py)

### Fisher predicts sensitive directions

At the final 64-token K1 checkpoint, matched perturbations along four leading predictive-Fisher directions produced **4.489× [4.225, 4.777]** the predictive KL of the covariance directions. The corresponding T0 ratio was **4.487× [4.224, 4.775]**. The K1 Fisher perturbations produced 0.00004188 nats, near 0.00004324 predicted by the local quadratic on development data. Both final readers reached about 6.08× at 128 tokens. Centered AGOP identified comparably sensitive directions. Thus large activation variation provided a poor proxy for output sensitivity on these frozen checkpoints, in either architecture. [Exact pullback, perturbations and subspace overlaps](../../results/general_benchmarks_evidence_loss/ld-predictive-fisher-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-predictive-fisher-scheduling.txt)

## LD06-E003 · Which trained Llama reads matter?

The native trajectory showed all 256 support rows acquired nonzero first Adam moments very early, while domain contrasts increased in some layers and collapsed in another. Freeze each final bank and evaluate one layer at a time. Keep the same selected keys and scores. Compare a fixed reassignment of learned values, replacement by the validation mass-weighted mean for the test domain, and replacement by the equally pooled means across domains. Mean replacements preserve a constant contribution while removing per-token value selection. The domain-specific comparator is supplied the benchmark's source domain.

Use 24 new nonoverlapping 512-token windows from each of WikiText, CodeSearchNet and synthetic arithmetic. These windows exclude the earlier first-32K benchmark and the 12 archived trajectory test windows. Keep all other checkpoints, positions and projections fixed. Require at least **0.02 nats** larger next-token loss under last-layer reassignment and a positive paired interval for each of the two natural corpora. Report changes by layer and the extent to which domain constants recover native performance. [Frozen layer and domain interventions](../../scripts/audit_kam_llama_support_layers.py)

### Causal support use is strongest early

Reassigning values at the four adapter sites increased WikiText loss by **0.02981, 0.02701, 0.01476 and 0.00540** nats in layer order. On CodeSearchNet Python the increases were **0.03941, 0.03069, 0.01726 and 0.00561**. Synthetic arithmetic was more sensitive at every site, with increases of 0.19158, 0.17048, 0.11038 and 0.03649. The two natural corpora missed the last-layer gate. Their early-layer changes had positive paired intervals. Replacing the first site's reads with domain development means cost roughly 0.0005 nats on WikiText, 0.00942 on Python and 0.08052 on arithmetic. This comparison probes token-specific routing beyond a domain average. [Layerwise effects, three seeds and confidence intervals](../../results/general_benchmarks_evidence_loss/ld-llama-layer-values-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-llama-layer-values-scheduling.txt)

## LD04-E004 · Fixed-history positional phase

Exact-posterior training fits 64-token behavior closely and keeps a substantial 128-token oracle gap. Keep history tokens, parameters, causal mask and readout fixed. On 384 new independent matrices at each width, shift every sinusoidal phase by the same 64 or 128 coordinate units, or remove the positional term. At width 128, also compare a global shift that sets the final position to phase 63 and a linear compression into phases 0–63. The global shifts preserve relative phase differences. The compression changes relative spacing. No comparison changes the number of transitions or keys available.

Use both trained objectives, both architectures and all three paired seeds at update 4,096. Report output divergence from the native predictions and gap to the unchanged count oracle. Require the final-phase condition on posterior-trained K1 to reduce 128-token KL by at least **0.02 nats**, with negative upper paired bound and improvements in two seeds, before promoting phase alignment. Removing or changing absolute phases at fixed 64 tokens is a causal sensitivity check. The alignment conditions can motivate matched training with varied phases if helpful. [Position-only evaluator](../../scripts/audit_kam_markov_position_offsets.py)

### Common phase shifts break short-width predictions

A 64-position shift of the input sinusoid at width 64 raised K1 KL from **0.0009 to 0.5071** nats, and T0 from **0.0011 to 0.4942**, on the two posterior-trained readers. At 128 tokens, aligning the last position to the training endpoint increased K1 KL by **0.08673 [0.06940, 0.10394]** nats and missed the gate. Stretching the same training phase span over 128 tokens was a secondary comparison. It moved K1 from 0.1436 to 0.0993 nats and T0 from 0.1395 to 0.1117. The sinusoid's position-only Gram matrix is invariant under a common shift. Cross terms with token embeddings and the model's learned projections can still change. [Fixed-history controls](../../results/general_benchmarks_evidence_loss/ld-position-attribution-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-position-attribution-scheduling.txt) · [Sinusoid and predictive identities in Lean](LearningDynamics.lean)

## LD04-E005 · Train for phase and length transfer

Large prediction changes under common phase shifts at fixed width implicate the learned use of absolute inputs. At matched parameters, exposures and exact posterior supervision, compare the original sinusoid, the same sinusoid with independent training offsets from −128 to 128, and one causal rotary attention control. Use three fresh paired seeds, both decoder-only and learned-bank readers, and 64-token training episodes. Fixed-offset rotations share Q/K projection shapes and remove the additive absolute encoding. Check ordinary phase-zero output exactly for the sinusoid and its translated implementation, and verify the rotary score response to a common shift before each fit. Record measured time separately because the rotary control changes the attention implementation. [Primary rotary attention paper](https://arxiv.org/abs/2104.09864) · [Control implementation](../../kam/transformer/positional_controls.py)

At the 4,096-update checkpoint, require **0.02 nats lower** held-out 128-token KL, a negative upper paired interval and directional agreement in at least two seeds versus the absolute baseline. The 64-token upper regression bound must stay within **0.01 nats**. Also score 192, 256, an independent +128 offset and the predeclared 8,192-update endpoint. Keep checkpoints and held-out matrix draws common across positional modes. [Matched trajectory protocol](../../scripts/kam_markov_relative_position.py)

### Randomized absolute positions pass the transfer gate

| 4,096 updates | 64 tokens | 128 tokens | 192 tokens | 256 tokens |
|---|---:|---:|---:|---:|
| K1 fixed absolute | 0.00113 | 0.12774 | 0.20521 | 0.24074 |
| K1 randomized offsets | 0.00274 | 0.00691 | 0.01479 | 0.06691 |
| K1 rotary | 0.00266 | 0.24825 | 0.37687 | 0.47705 |
| T0 fixed absolute | 0.00138 | 0.12232 | 0.19402 | 0.21999 |
| T0 randomized offsets | 0.00281 | 0.00721 | 0.01483 | 0.06678 |
| T0 rotary | 0.00270 | 0.25094 | 0.37774 | 0.47642 |

At 128 tokens, jitter reduced K1 KL by **0.12083 [0.11105, 0.13100] nats** and T0 KL by **0.11511 [0.10544, 0.12506]**. All three directions agreed in both arms. The 64-token upper regression bounds were 0.00181 and 0.00167. A +128 phase still raised 128-token KL by about 0.091 nats in both jittered models. Rotary showed a maximum pilot logit error below 0.0000005 for that common translation and its 128-token KL was higher. This controls common phase dependence and leaves other length effects present. At 8,192 updates both jittered 128-token results were around 0.003. [All endpoints and compute profiles](../../results/general_benchmarks_evidence_loss/ld-relative-position-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-relative-position-scheduling.txt)

## LD06-E004 · Does the live dot advantage require earlier token access?

The native parameter-matched dot adapter rereads prompt-token states. The fixed KAM support read uses the current state only, after the same frozen Flash backbone has contextualized it. Remove progressively more past keys from only the fitted dot adapter. Its query and key projections, output map and all backbone attention stay fixed. Include a matched math-kernel full-history dot baseline to isolate the local band rule and retain the original native dot and KAM readers.

Use the 24 reserved 512-token windows per domain from the layer intervention, plus the length-matched 4K WikiText and GovReport windows. At 512 test one, eight, 32 and 128 positions per query, including the query token. At 4K test one, 32, 256 and 1,024. Require the 32-position limit to erase at least half the dot-over-KAM loss difference and increase dot loss with a positive paired interval on both 512-token natural corpora. Require at most 0.02 nats mean absolute per-window discrepancy between the full math and native dot paths. The 4K endpoints are descriptive transfers on the fixed longer panels. [Controlled window evaluator](../../scripts/audit_kam_llama_live_history.py)

### Most of the gap survives a one-position read

| Corpus and context | Native KAM minus dot NLL | Cost of a 32-position dot window | Cost of a one-position dot window |
|---|---:|---:|---:|
| WikiText, 512 | +0.04109 | +0.00778 | +0.01138 |
| CodeSearchNet Python, 512 | +0.06557 | −0.00271 | +0.00808 |
| Synthetic arithmetic, 512 | +0.16125 | +0.00846 | +0.04327 |
| WikiText, 4K | +0.01344 | +0.00184 | +0.00494 |
| GovReport, 4K | −0.00594 | +0.00273 | +0.00450 |

All values are nats. Window costs use the full math-backed reader as reference. Its mean absolute per-window difference from native dot stayed below 0.0024 nats on both primary natural corpora. At 32 positions, the WikiText cost was **0.00778 [0.00545, 0.01004]** and Python was **−0.00271 [−0.00597, 0.00009]**. A one-position adapter kept about 73% of its WikiText gain and 88% of its Python gain. The frozen Llama backbone still attends to the original context for all these arms. [Every window and paired interval](../../results/general_benchmarks_evidence_loss/ld-llama-live-history-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-llama-live-history-scheduling.txt)

## LD04/LD11-E001 · Hold labeled absolute positions fixed while extending history

Train sinusoidal K1 and T0 with randomized offsets using the same 128-token inputs, parameter counts, and number of labeled positions for every arm. With short supervision, score only the first 64 positions of each sequence. With mixed supervision, score positions 65 to 128 on half the sequences and apply an additional −64 offset to those rows. Score the first 64 positions on the remaining half. Each supervised absolute phase is identical in its paired arm. The causal mask prevents any suffix token from informing a short target. The intended difference is supervision with up to twice as many earlier tokens and pairwise positions. Record measured time and memory in both arms.

Use three fresh paired seeds and an equal 16,777,216 labeled targets per arm through the final update. Inspect independent validation, test and prior-shift draws. A successful primary result at update 4,096 needs at least **0.02 nats lower** 256-token KL under mixed supervision, an upper paired bound below zero and agreement in at least two seeds. Cap the 64-token upper regression bound at **0.01 nats**. Score 128, 384 and 512 tokens, a +128 phase test, and the predeclared 8,192-update checkpoint as secondary diagnostics. [Matched phase and history runner](../../scripts/kam_markov_phase_matched_curriculum.py)

### Additional history supervision helps at 128 and hurts at 256

At 4,096 updates, K1's 128-token KL went from **0.01098 to 0.00375** nats under mixed supervision. T0 went from **0.01116 to 0.00389**. At the registered 256-token endpoint, K1's KL increased from **0.09098 to 0.13031** with paired change **+0.03933 [0.03577, 0.04303]**. T0's increased from **0.09011 to 0.12802**, paired change **+0.03791 [0.03441, 0.04155]**. Both missed the advancement rule. The reversal persisted through 8,192 updates and the separate shifted-prior panel. All four arms shared full input and labeled phase digests within each seed. Matching supervised absolute phases still allows the longer inputs to expose earlier phases. [Held-out widths, offsets and prior shifts](../../results/general_benchmarks_evidence_loss/ld-phase-curriculum-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-phase-curriculum-scheduling.txt) · [Plotted comparison](../demo/media/markov-length-transfer.png)

## LD09-E001 · Gradient overlap and actual optimizer interference

Freeze the original final and early Llama adapter states at updates 16, 64 and 256. Use the original WikiText, CodeSearchNet Python and synthetic arithmetic objectives. Use eight new 512-token validation windows to form one domain-specific gradient, and 12 fresh windows to measure the independent loss response per target domain. Separate full-vector and layerwise gradient cosine, normalized KAM route overlap, and overlap of value-row gradient magnitudes.

Starting from the same weights and AdamW state, apply one clipped update per domain using the checkpoint learning rate and original teacher weight. Also apply one step with zero current gradient to capture the contribution of optimizer history and weight decay. Keep untouched loss and the zero-gradient reference separate. Report the directional derivative from the actual parameter delta alongside held-out realized loss. Require at update 256 at least **0.001 nats less** positive off-diagonal loss in KAM than dot, an interval above zero and favorable directions in two seeds. Average the positive part of each direction's mean incremental loss, with zero-gradient updates as reference. Independently bootstrap windows within target domains and keep the three fit seeds paired. This is a local one-step study. [Frozen optimizer and independent gradient runner](../../scripts/audit_kam_llama_gradient_interference.py)

### No practically important late interference benefit

After subtracting the zero-current-gradient AdamW step, the final positive off-diagonal loss was **0.0000017** nats for KAM and **0.0001760** for dot. Their difference was **0.000174 [−0.000039, 0.000348]**, below the prespecified 0.001 gate. At step 16 the advantage estimate was 0.000586, and at step 64 it was −0.000073. The WikiText–Python KAM gradient cosine turned from about +0.69 at step 64 to −0.25 at step 256. Yet the final WikiText update lowered Python loss by 0.00030 nats relative to the zero-gradient reference. The first-order estimate from the actual weight displacement agreed with held-out loss signs in 12 of 27 KAM and 14 of 27 dot seed-by-direction comparisons at the final age. These steps are small and the local measurements are sensitive to low-precision nonlinearities. The results leave longer-run interference open. [Actual AdamW updates and overlap matrices](../../results/general_benchmarks_evidence_loss/ld-gradient-interference-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-gradient-interference-scheduling.txt)

## LD06-E005 · Fit local nonlinear and local attention controls

The frozen intervention attributed under one fifth of the natural 512-token dot advantage to its ability to reread over 32 positions. Holding weights fixed can understate how a local model learns to compensate. Refit two controls with the same frozen Llama, four sites, exact trainable count, three seeds, exposure digest, optimizer and forward KL. One control uses a tokenwise two-layer SiLU transformation between the same down and up projections. Its hidden width is 128, so its two internal matrices together match the four 64-square dot projections. The second control keeps the dot parameters and restricts causal reads to eight positions from the first fit step.

Freeze the existing 512-token and 4K natural panels. Compare to the native KAM and dot scores from identical inputs and suffix labels. The primary gate requires recovering at least half of the native dot gain over KAM on both WikiText and Python at 512 tokens, with positive paired intervals and favorable signs in at least two seeds. Synthetic arithmetic, 4K WikiText and 4K GovReport are secondary. Check initialization identity, stored parameter counts, and the stated input dependencies directly. [Matched local adapter fit and sealed comparison](../../scripts/audit_kam_llama_local_mixers.py)

### Tokenwise SiLU and eight-token dot recover the gap

| Panel | Fixed bank NLL | Full dot NLL | Eight-position dot NLL | Tokenwise SiLU NLL |
|---|---:|---:|---:|---:|
| WikiText, 512 | 1.78301 | 1.74192 | 1.73835 | 1.73367 |
| CodeSearchNet Python, 512 | 1.16247 | 1.09689 | 1.08999 | 1.09041 |
| Synthetic arithmetic, 512 | 0.55165 | 0.39040 | 0.38936 | 0.38937 |
| WikiText, 4K | 1.92453 | 1.91109 | 1.90527 | 1.90679 |
| GovReport, 4K | 1.76096 | 1.76690 | 1.76082 | 1.76215 |

Both controls passed. Full-dot minus SiLU loss at 512 was **0.00825 [0.00337, 0.01263]** nats on WikiText and **0.00648 [0.00254, 0.01042]** on Python. Both effects favored SiLU in all three seeds. The 4K GovReport interval comparing SiLU with KAM spanned zero. Because the Llama backbone remains contextual, a local adapter can transform information already present in its current token representation. The full-corpus tests use their own locked evaluation geometry. [Held-out measurements and fit receipts](../../results/general_benchmarks_evidence_loss/ld-local-mixers-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-local-mixers-scheduling.txt)

## LD03-E001 · Reproduce delayed generalization before testing support memory

Use modular addition at prime 113, reading the output at a separator after the two operands. Match the published one-layer ReLU architecture, learned positions, untied output, 128 channels, four heads, 512 feed-forward units and no normalization. Use full-batch AdamW with learning rate 0.001 and weight decay 1 for 40,000 updates. Reimplement the model and split using this repository's independent seeds and parameter initialization. The reference arm uses 30% of the ordered operand pairs. Record how many test pairs have their swapped version in training. [Published setup](https://arxiv.org/html/2301.05217v3#S3) · [Original delayed-generalization study](https://arxiv.org/abs/2201.02177)

Observe test accuracy and loss at the fixed checkpoints. In at least two of three reference seeds, require 99% train accuracy while test accuracy is at most 15%, followed at least 1,000 updates later by test accuracy of 95% or more on two consecutive observations. For the efficiency control, compute only the last query and the last MLP position. Check double-precision forward and backward agreement with an all-query causal implementation. GPU graph replay preserves the full batch and checks the counted optimizer steps. An exact rotation baseline independently solves all 12,769 pairs.

After the reference gate, compare the original decoder, widened feed-forward control and learned top-four bank under a new split that groups each unordered pair and its reversal. Match trainable counts within 0.5% for the widened and bank variants and require exact initialization parity between bank and original. Select five embedding frequencies from weights alone. Evaluate frozen frequency-removal and norm-matched perturbations on the held-out split, and separately test removal of the fitted bank. Accuracy, timing and causal sensitivity are distinct endpoints. [Reproduction and matched-trial harness](../../scripts/kam_modular_addition_dynamics.py)


## LD03-E002 · Keep swapped operands in one split

Require that K1 must reach the same sustained 95% held-out threshold in at most **80% of T1's observed updates** in at least two paired seeds. Require final held-out accuracy within one point of T1 in all three. A comparison without a recorded threshold crossing in either arm is censored and cannot count as a timing win. Report truncated histories, first in-sample fit, wall time and peak memory for all three arms. The grouped split is disjoint from its own fitting pairs up to operand order. Its pairs can overlap the reference experiment because both experiments enumerate the same finite arithmetic grid.

### Reference delayed generalization reproduced

All three ordered-split references reached at least 99% train accuracy by update 300, when held-out accuracy was between **0.49% and 1.36%**. Sustained 95% held-out accuracy first appeared at updates **5,000, 14,000 and 24,000**. Final held-out accuracy ranged from **99.91% to 100%**. At the final checkpoints, removing five dominant input frequencies lowered held-out accuracy to 0.84–1.34%. Random perturbations of matched norm left it at 78.68–86.92%. Removing dominant frequencies checks an embedding dependency. The complete circuit identification remains separate. The graph-captured reference took about 75 seconds per seed, including evaluation and checkpoint timings. [Reference traces and ablations](../../results/general_benchmarks_evidence_loss/ld-grokking-reference-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-grokking-reference-scheduling.txt)

### All swap-grouped arms fail to generalize at this coverage

All nine runs reached the in-sample threshold by update 300. At 40,000 updates, held-out accuracy ranged from **0.07% to 0.22%** across the three parameterizations and seeds. No run crossed the stable 95% gate. The three bank runs used roughly **1.81–1.82 times** the widened controls' training-and-audit wall time. Removing the fitted bank at the endpoint changed NLL by at most 0.020 nats in magnitude without improving accuracy. The original capture path attempted a host index range check. The successful exact top-k path uses shape-only checks for generated indices and verified bitwise predictions and gradients on 64 open-gate inputs for each seed. [Grouped trajectories and capture receipts](../../results/general_benchmarks_evidence_loss/ld-grokking-grouped-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-grokking-grouped-scheduling.txt)

The reference's 3,830 ordered rows represented **3,244–3,265** distinct unordered pairs. The grouped fit had almost the same ordered rows and **1,932** distinct unordered pairs. For two different orientations in a simple random sample of size m from N ordered rows, the chance of seeing at least one is 1 − (N − m)(N − m − 1) / [N(N − 1)]. The ordered reference's aggregate errors imply **at least 99.87%** final accuracy even if every error is on items with neither orientation seen. The matched coverage study holds the strict held-out identities fixed and varies the number of unordered groups and which orientations supply the remaining exposures.

## LD04-E006 · Separate absolute phase coverage from exact-count use

Freeze both position-randomized curricula after 4,096 updates. Measure 64, 128, 256 and 512 visible tokens on independent Markov streams. Keep token order and relative spacing fixed while setting the last token's phase to −64, 32, 128 or 256. The primary phase 32 lies inside the common labeled phase range. Require it to remove at least **0.02 nats** of the mixed-minus-short KL penalty at 256, with a positive paired interval and direction in two seeds. Earlier positions can still extend beyond the original exposure range under this intervention.

For the same width and phase combinations, use fresh matched histories with a common last 16 tokens. Reordering by an Euler traversal preserves every transition count. A separate permutation of early symbols preserves token frequencies while changing transition counts. Check the oracle probability, nuisance sensitivity, and whether the observed change follows the oracle's count response. Report the established thresholds for all cells and retain any matching failures. [Coverage and count diagnostic](../../scripts/audit_kam_markov_phase_coverage.py)

### A position-only intervention reverses the 256-token result

The native 256-token K1 mixed-minus-short loss was **+0.03838** nats on the new ordinary panel. Moving only the position origin so that the final token used phase 32 changed the gap to **−0.22305**. The preregistered recovery metric was **0.26143 [0.24777, 0.27536]** nats. T0's corresponding recovery was **0.26434 [0.25047, 0.27851]**. Much of the reversal at phase 32 came from deterioration in the short arm. At the secondary phase 128, both K1 arms improved over their native phases, and the mixed arm reached **0.00763** nats. It passed the separate count gate at phases 32 and 128. At phase 128 it preserved output under reordering to 0.00029 nats of mean Jensen–Shannon change and reached **0.947** oracle response projection with **0.981** cosine. The equivalent T0 passed too. At width 512, both readers still missed the count gate at every phase. [Fresh ordinary and controlled results](../../results/general_benchmarks_evidence_loss/ld-phase-coverage-summary.json) · [GPU receipts](../../results/general_benchmarks_evidence_loss/ld-phase-coverage-scheduling.txt)

## LD12-E001 · Evaluate an unannounced change in the transition rule

Use fresh Markov sequences with an independently drawn second transition matrix. Keep the original matrix throughout one quarter of episodes. In the remaining episodes, draw a hidden switch uniformly from transitions 32 through 96. The reader sees only the prefix and its own fixed model of possible switches. At each visible symbol, update each hypothesis's posterior weight using only the transition that has already arrived. Reset that hypothesis's counts at its candidate boundary. Predict by averaging its next-symbol probabilities with the current weights. Exhaustively compare this update with a separate likelihood calculation on every binary path of length seven.

Compare the online mixture with full stationary counts, a sliding window and discounted counts selected on disjoint development data, and a diagnostic with the actual boundary supplied. Require at least **0.02 nats** lower expected next-token loss than stationary counts over transitions 96 through 127, a negative upper 95% interval and at most **0.03 nats** upper loss on the no-switch subset. Keep selection fixed on a second cohort with a sharper transition prior and later possible switches. Also compare the three frozen K1 and T0 short and mixed curricula at widths 64, 128 and 192, with native positions and a fixed final phase of 128. These neural readers keep their parameters fixed during inference. [Prefix filter](../../kam/data/markov_switching.py) · [Disjoint development, evaluation and GPU runner](../../scripts/benchmark_kam_markov_switching.py)

### An explicit online count state handles the hidden switch

On 768 held-out episodes, the mixture reduced expected loss by **0.14778 [0.13849, 0.15728]** nats versus stationary counts and by 0.22442 nats over the first 16 evaluated transitions after a switch. On the 176 retained episodes, the cost was **0.01077 [0.00752, 0.01459]** nats, below the no-switch cap. The best fixed window and discount rates on development incurred costs of 0.07176 and 0.09015 nats on retained episodes. On the separate 768-episode prior-and-boundary shift, the frozen mixture still lowered expected loss by **0.13094 [0.11778, 0.14447]** overall.

The position-adjusted frozen K1 mixed model scored **1.80697** nats at 128 tokens, versus **1.66769** for the online count mixture on the same histories. The paired gap was **0.13928 [0.12457, 0.15406]** nats. The larger gap under switching places a limit on claims about the decoder's in-context adaptation. The count model uses a known family of potential regime changes and writes sufficient statistics, while the frozen decoder was fitted on stationary episodes. [Held-out outcomes and matched slices](../../results/general_benchmarks_evidence_loss/ld-temporal-switching-summary.json) · [CPU and GPU receipts](../../results/general_benchmarks_evidence_loss/ld-temporal-switching-scheduling.txt)

## LD13-E001 · Replicate the local adapter result on full benchmarks

For the already fitted tokenwise SiLU and eight-position adapters, score complete WikiText-103 and all 200 GovReport reports at 4K and 8K. Reuse the published source tokens, report boundaries, stride and paired KAM/dot readouts. Require at least **0.5% lower 8K perplexity** than dot with a paired source interval below zero. Both complete corpora are required to claim a broadly lower perplexity. At the full scale, use identical Flash in the frozen backbone and the prescribed kernels for each adapter.

The tokenwise SiLU adapter also runs on the original five fixed benchmark splits, including isolated Python grading for HumanEval and MBPP and the same marked GSM8K metric. Use the original prompts and matched cache budget. The tokenwise adapter needs no persistent adapter cache. Run the original cached-versus-uncached numerical check before evaluation. The general transfer gate requires every paired 95% lower bound for SiLU minus full dot to stay above **−2 percentage points**. Report each full score regardless of this decision. [Published benchmark protocols](BENCHMARKS.md#matched-llama-3-benchmark-results) · [Frozen matched evaluation](../../scripts/eval_kam_local_mixer_transfer.py)

### Independent WikiText and standard benchmark results

On the complete **289,075-token** WikiText test, KAM scored **6.569** perplexity at 8K, dot **6.491**, eight-position dot **6.452**, and SiLU **6.452**. The local controls' relative changes versus dot were **−0.609% [−0.697%, −0.531%]** and **−0.605% [−0.717%, −0.499%]**. Both passed the declared WikiText comparison. Every seed favored both local controls. At 4K their perplexities were 6.495 and 6.499, against 6.529 for dot. [Full strided target records](../../results/general_benchmarks_evidence_loss/ld-mixer-wiki-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixer-wiki-scheduling.txt)

The SiLU adapter scored **50.20% HumanEval**, **48.93% MBPP**, **30.81% GPQA Diamond**, **60.79% MMLU**, and **75.01% marked GSM8K**. Its clearest improvement over dot was marked GSM8K at **+3.51 [2.05, 5.00] points**. It exceeded KAM on GPQA by **2.86 [0.34, 5.56] points**, while KAM led SiLU on MMLU by **0.60 [0.31, 0.90] points**. HumanEval's **−2.44-point** lower interval versus dot missed the two-point guardrail. The combined five-task criterion therefore failed. The coding outputs were generated before grading, and the rerun extended the existing grader's protocol label to recognize this adapter while preserving the original isolation and full-program mode. [Benchmark scorecard](BENCHMARKS.md#local-controls-on-full-benchmarks) · [Paired outcomes](../../results/general_benchmarks_evidence_loss/ld-mixer-classic-summary.json) · [GPU and isolated-grade accounting](../../results/general_benchmarks_evidence_loss/ld-mixer-classic-scheduling.txt)

## LD05/LD06-E006 · Restore local rank at matched capacity

In a fixed top-four region, a normalized weighted sum of constant support values can change only in the span of three value differences. If the weights are differentiable there, the Jacobian of that correction factors into matrices with an intermediate dimension of three. A linear output projection can only preserve or reduce this rank. The full residual includes the identity path, and crossing a routing boundary can change the active span. [Lean factorization and rank bounds](LearningDynamics.lean)

Compare four trained mechanisms under the same parameter count, input exposure, backbone and optimizer. The full-width SiLU control is already fitted. Fit its identity-activation counterpart from the same initialization, and two hybrids that allocate half of the original 256-value storage to an additional rank-capable width-64 local map. The hybrids share 128 fixed keys and learned values and differ only in identity versus SiLU in the two-matrix map. Estimate the analytic intermediate Jacobian on 32 sampled token positions per domain and layer. Verify the formula against automatic differentiation in double precision.

Require a new arm to recover half the existing full-dot gain on the natural 512-token panels, with positive paired intervals and favorable directions in at least two seeds. For a hybrid support-specific claim, additionally require at least **0.005 nats** more loss when removing only its bank on both natural panels, with positive paired intervals. Removing only the local map is a separate diagnostic. Repeat checks on synthetic arithmetic and the predeclared 4K panels without fitting on those inputs. [Fixtures, matched fits and intervention runner](../../scripts/audit_kam_llama_local_rank.py)

### A linear map restores rank and recovers the natural-panel loss

Across both primary natural panels, every site had a median numerical correction rank of **3** in fixed-bank KAM and **64** in the matched linear and SiLU paths. Within the 64-dimensional pre-output correction, the median number of directions accounting for 90% of squared singular-value energy rose from one to three in KAM to 27–28 in the linear control. The double-precision analytic and automatic differentiation checks passed. At 512, the tokenwise linear adapter scored **1.73093 nats on WikiText** and **1.08932 on Python**, ahead of the re-read fixed bank at **1.78342** and **1.16340**. The original trained dot scored 1.74192 and 1.09689 on the same records. The source content was projected by the unchanged frozen backbone before all these local adapters.

Removing the local map from either hybrid raised WikiText loss by **0.163–0.165 nats** and Python loss by **0.213–0.214 nats**. Removing the bank gave changes between **−0.00057 and +0.00090 nats** across the primary panels. Both bank comparisons missed the registered 0.005 gate. These interventions identify the working branch of the hybrid and locate a rank limit of this constant-value parameterization. [Analytic ranks, fixed branch removals, and source intervals](../../results/general_benchmarks_evidence_loss/ld-local-rank-summary.json) · [GPU accounting](../../results/general_benchmarks_evidence_loss/ld-local-rank-scheduling.txt) · [Interactive rank derivation](https://www.raulv.dev/KAM/supports.html#support-rank)

## LD13-E002 · Check prefill latency on two GPU types

Time the frozen backbone, full dot, tokenwise SiLU, and fixed bank on the same 24 GovReport requests, three fit seeds, and RTX PRO 6000 and L4 GPUs. Each request supplies paired 4K and 8K context. Score the last 128 labels. Measure synchronized wall time, device events and peak allocation above the loaded model on a common path. Warm each policy and balance order across requests and repeats. Summarize within each device because the numerical and serving contracts can differ across GPUs.

Within fixed-bank KAM, compare the ordinary generated-index validation with the existing shape-only path. PyTorch top-k generates indices bounded by the scored width. The requested optimization removes the redundant host synchronization solely for those generated indices. Require bitwise agreement of every scored token loss and a **5%** median paired wall-time gain with a positive paired interval to claim practical savings. Compare the other policies on measured prefill cost independently of full-corpus quality. [End-to-end latency and exactness harness](../../scripts/benchmark_kam_adapter_portable_latency.py)

### Exact generated indices have negligible full-model cost

Both the checked and generated-index paths gave **18,432 bitwise-identical token losses per device and width**, for 73,728 total. Removing the host check changed paired median prefill time by at most 0.04% on RTX PRO 6000 and L4. The original KAM median/p95 at 8K was **454/457 ms** on RTX and **2,807/2,887 ms** on L4. At 4K it was **198/200 ms** and **1,322/1,354 ms**, respectively. The measured peak added allocation was identical across policies within each width, about 489 MB at 4K and 977 MB at 8K. The generated-index path enabled graph capture in the separate small-model training study. [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-portable-adapter-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-portable-adapter-scheduling.txt)

## LD12-E002 · Match adaptation data and isolate trainable paths

Start from each of the three paired stationary, mixed-history checkpoints. Give both architectures the same fresh switching trajectories and the same exact prefix-only predictive targets. Compute this teacher once per seed in a CPU job and reuse it across GPU arms. Train the untied readout alone and the full model in both architectures. For learned-bank KAM also train only the bank's keys, values, global vector and gates. Use the same optimizer, 2,048 updates, randomized starting phases and **4,194,304 supervised targets** in each fit. Check that all frozen tensors remain unchanged. Keep episode-predictive inference separate from these offline updates.

Use three distinct out-of-fit panels. The late-switch panel has newly drawn matrices and a switch-time range partly outside the fit range. Test the bank-only arm at width 128 against its frozen starting checkpoint. Require a reduction of at least **0.02 nats** in expected held-out token loss, a positive paired interval and signs in two seeds, and recovery of at least half the full K1 update's gain. Report trainable parameters and KL to the fixed mixture teacher alongside this decision. [Offline adaptation and CPU teacher pipeline](../../scripts/kam_markov_switch_adaptation.py)

### Bank-only fitting helps relative to its stationary start

At 128 tokens, bank-only fitting reduced expected loss by **0.05302 [0.04450, 0.06185] nats**, recovering **65.31%** of the full K1 improvement while updating **6,242 of 63,538** weights. The two full fits each gained about 0.081 nats and the readout alone gained about 0.0013. Bank fitting raised loss on the late-switch 64-token cohort. This experiment uses offline supervision from the same prefix-only teacher. [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-switch-adaptation-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-switch-adaptation-scheduling.txt)

## LD03-E003 · Vary pair coverage and order independently

The swap-grouped trial failed to generalize in all arms. At a 30% ordered-row budget, random ordered sampling touches more distinct unordered pairs than sampling 30% of complete unordered groups. Test that difference explicitly. Keep 3,830 input rows and 40,000 full-batch updates per fit. Use either 30% of unordered groups or the number touched by an independent 30% ordered-row split. Select one random order per included group. Spend the remaining rows either repeating selected orders or presenting the reversal of the same selected group. Within each coverage level, the two variants have the same unordered examples, labels and minibatch positions. Compare both coverage levels on the same held-out groups, strictly disjoint from the larger training set up to operand order.

Across three new seeds, require increasing coverage in the reversal condition to improve final held-out accuracy by at least **20 percentage points** and reach stable 95% accuracy in at least two seeds. Also compare the pure and wider decoders with learned-bank KAM in the high-coverage reversal condition. Train all arms on L4 with the same graph capture settings and verify the generated-index check on each KAM seed. [Grouped coverage and reversal harness](../../scripts/kam_modular_addition_coverage.py)

### Coverage is necessary in this factorial and reversal exposure improves consistency

At an identical budget of 3,830 rows, raising fit coverage from 1,932 to 3,265–3,281 unordered groups raised final strict holdout accuracy from **0.06–0.19% to 100%** across all three baseline seeds in the reversal condition. The high-coverage baseline with repeated orders reached 100% in two seeds and 0.46% in the third. Reversal exposure at high coverage brought sustained 95% accuracy forward from 24K to 6K–8K updates in the two successful repetition seeds. At low coverage both order conditions stayed under 0.2%. In the high-coverage reversal condition, the KAM model reached sustained 95% at 32K, 8K and 8K updates. The widened decoder reached it at 24K, 8K and 10K, and the small decoder at 28K, 6K and 8K. This supports a role for coverage and supervision symmetry in this task. [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-modular-coverage-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-modular-coverage-scheduling.txt)

## LD12-E003 · Share filter state for future switch hypotheses

A candidate switch that has yet to occur has the same visible-data likelihood and next-state prediction as the no-switch model. Add its prior mass to the other pending candidates while maintaining one stationary state. When its possible switch arrives, instantiate its own count state and start its weight from the stationary prefix likelihood. Run identical CPU inputs through the original enumerated and compact filters, with paired execution order. Require probabilities and switched-state posteriors to agree within **10⁻¹²**, at least **20%** median elapsed-time savings on 384 histories of length 64, and a positive paired interval on the preregistered timing difference. Report logical peak storage in the count tables separately. [Exact compaction](../../kam/data/markov_switching_compact.py) · [Independent CPU timing](../../scripts/benchmark_kam_switch_compaction.py)

### Compact CPU filtering preserves the full predictive law

On the registered 384-by-64 workload, elapsed time fell from **0.216 to 0.034 seconds** on an AMD EPYC 7702, with a median paired reduction of **84.10% [82.81%, 87.01%]**. Count-table peak storage dropped from **12,976,128 to 6,488,064 bytes** on that short workload. At length 192, all candidate switches have become plausible active states and the count storage matches while paired wall time still fell **32.13% [30.64%, 32.55%]** at batch 384. The maximum probability discrepancy across all five shapes was **2.15 × 10⁻¹⁴**, below the registered tolerance. This comparison covers the synthetic transition filter on CPU. [Exactness and paired timing](../../results/general_benchmarks_evidence_loss/ld-switch-compaction-summary.json) · [CPU accounting](../../results/general_benchmarks_evidence_loss/ld-switch-compaction-scheduling.txt)

## LD13-E003 · Test continuation choice on the full HellaSwag validation set

Score the already fitted tokenwise SiLU adapter on all 10,042 original HellaSwag contexts and four continuations per context. Reuse the original L4 padding, tokenization, source clusters and log-likelihood scoring. Character-normalized accuracy is primary. Require the paired lower interval versus full dot to stay within two percentage points. Report summed and token-normalized accuracy as sensitivity checks. [Existing full benchmark](HELLASWAG_MATCHED.md) · [Matched local adapter scoring](../../scripts/eval_kam_mlp_hellaswag.py)

### Full continuation ranking matches the dot reference

On 10,042 questions, SiLU scored **77.76%** by character-normalized likelihood, compared with **77.83%** for dot, **77.00%** for fixed KAM and **75.81%** for untouched Llama. The paired SiLU–dot difference was **−0.07 points [−0.24, 0.10]**, within the registered two-point guardrail. The SiLU–KAM difference was **+0.76 points [0.52, 1.02]**. Token-normalized and summed scores are included in the receipt. [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-mlp-hellaswag-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mlp-hellaswag-scheduling.txt)

## LD13-E004 · Test the factorized linear path on both complete corpora

The matched linear refit recovered the local gain on the 512-token natural panels. Freeze these three trained checkpoints and score all original WikiText-103 and GovReport targets in the same 4K and 8K windows, with the previously frozen KAM, dot and SiLU results as controls. The primary threshold is at least **0.5% lower perplexity** than dot at 8K and a paired upper interval below zero on each corpus. Report the paired SiLU comparison regardless of this decision. The only adapter activation removed relative to SiLU was the internal nonlinearity. Shared backbone and RMS normalization remain. [Frozen corpus scorer](../../scripts/eval_kam_linear_full_corpora.py)

### Linear and eight-position controls transfer to both complete corpora

On **289,075 WikiText targets** and **2,047,873 GovReport targets**, the tokenwise linear adapter reached **6.430** and **6.097** perplexity at 8K. Relative to full dot, the paired reductions were **0.941% [0.835%, 1.047%]** and **0.706% [0.666%, 0.745%]**, clearing both gates. Eight-position dot cleared both as well, with 8K perplexity **6.452** and **6.103**. On GovReport, the eight-position comparison with fixed KAM remained within 0.10% on both sides. The linear and fixed-bank point estimates on GovReport were 6.097 and 6.101. Tokenwise SiLU scored **6.452** and **6.112** and missed the practical size gate on GovReport. Relative intervals condition on the three fitted seeds. Coordinate, token and article/report identities are shared. [WikiText linear results](../../results/general_benchmarks_evidence_loss/ld-linear-wiki-summary.json) · [GovReport linear results](../../results/general_benchmarks_evidence_loss/ld-linear-govreport-summary.json) · [GovReport local-control results](../../results/general_benchmarks_evidence_loss/ld-mixer-govreport-summary.json)

## LD05-E007 · How much of the linear correction fits the active support span?

At each adapter site, use the normalized token representation supplied by the untouched backbone. Treat the matched linear adapter's correction map as a reference. Compute its best possible rank-three squared singular-value share using thin QR factors of its input and output projections. Then measure how much of the same map's squared Frobenius norm survives projection into the three-dimensional span of the fitted KAM values selected for that token. Bootstrap over 24 fixed windows per corpus. The primary descriptive threshold is that even the optimal rank-three map retains less than half the squared norm in every fitted site and seed. Validate the factored computation against direct matrices and include degenerate support spans. This compares local corrections conditional on the live inputs and applies the isotropic Frobenius measure. [Paired span projection](../../scripts/audit_kam_fixed_local_span.py)

### KAM's selected value spans capture little of the fitted correction

The ideal rank-three map retained **74.39–94.49%** of squared linear-map norm across the 12 fitted sites, so the below-half gate failed. The actual selected value spans retained **14.54–22.53%** on the fixed WikiText and GovReport windows. The four selected values can change across tokens. Within each active cell their difference span is small and empirically poorly aligned with the reference map. These are Frobenius measurements of representation geometry conditional on the frozen backbone activations. Lean proves that the orthogonal component of the reference is the unavoidable squared mismatch for any candidate in the same span, regardless of how the coefficients are chosen. [Projection error bound](LearningDynamics.lean) [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-fixed-local-span-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-fixed-local-span-scheduling.txt)

### Repairing observed routing ties leaves most of the alignment gap

The native BF16 scores tied at the fourth/fifth boundary on **2.08–10.42%** of the sampled tokens across domain, layer and seed cells. Divide the fixed-set repair bound in Lean by the token count. The mean retained energy can improve by at most the tie fraction times the optimal rank-three energy if all changes are confined to tied rows. Even giving each tied row the full optimal rank-three share, the resulting mean was bounded above by **30.16% of total energy** in every measured cell and **34.62% of the rank-three optimum** in every cell. This ceiling holds when untied rows keep their original spans. Higher-precision routing can also reorder close untied scores. [Per-cell bound and source hashes](../../results/general_benchmarks_evidence_loss/ld-span-tie-bound-summary.json) · [Lean finite-set repair bound](LearningDynamics.lean)

## LD12-E004 · Match the bank-only parameter budget

Refit the learned KAM bank and two bank-free local controls on the same already-frozen switching supervision. The bank-free controls insert 32-unit two-matrix residuals into the stationary decoder, with identity or SiLU between matrices. Each has the same 6,242 trainable weights and total parameter count as the learned-bank model. The new residuals start at zero output. Validate this identity and freeze every parameter outside the selected pathway. All arms share 2,048 updates and the same paired data. The learned bank starts from the corresponding stationary KAM fit, so its prior parameterization already differs from the bank-free decoder.

Freeze new test and late-switch panels, each with 512 episode identities absent from the earlier evaluation. At 128 tokens require bank-only adaptation to lower expected loss by at least **0.02 nats** versus the tokenwise SiLU control, with a paired interval below zero and favorable directions in at least two seeds. Treat the identity control and other lengths as secondary. [Equal-budget adaptation and scoring](../../scripts/audit_kam_matched_switch_adapters.py)

### Equal-budget local fitting wins at 128 tokens

The primary bank-minus-SiLU difference was **+0.02433 [0.01784, 0.03071] nats** on 512 new registered-schedule episodes. The local controls each update 6,242 parameters. The secondary 256-token effect was **−0.03048 [−0.03615, −0.02472]** under registered switch timing and **+0.00071 [−0.00669, 0.00823]** under the later timing. L4 fit times were 7.24–7.75 seconds for the bank and 3.89–4.61 seconds for the tokenwise controls. [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-matched-switch-adapters-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-matched-switch-adapters-scheduling.txt)

## LD06-E007 · Test quality after projecting the reference to rank three

Compress the fitted linear correction using the singular vectors of its composed map from normalized backbone hidden states. Select ranks 3, 8 and 64 directly from the trained weights. The rank-64 recomposition is a floating-point control for the change in factorization. Hold the trained backbone, source windows, output labels and adapter sites fixed. At rank three, require upper paired loss regression bounds within **0.01 nats** on both primary 512-token natural panels. Report 4K and synthetic arithmetic too. Count the compact stored matrices separately from the frozen backbone. [Low-rank reconstruction and holdout runner](../../scripts/audit_kam_linear_rank_truncation.py)

### Rank eight passes the short natural-panel quality gate

The rank-eight adapter uses **262,144 weights**, **87.9% fewer** than the original factorization. Its loss increased by **0.00308 [0.00197, 0.00424] nats** on WikiText and **0.00330 [0.00204, 0.00454]** on Python at 512 tokens. Rank three, at 98,304 weights, raised loss by **0.01727** and **0.01819** and missed the margin. At 4K, the rank-eight increases were **0.00315** on WikiText and **0.00300** on GovReport. Rank-64 recomposition intervals included zero for every panel. The full-corpus rank-eight replay uses the same rank and factors. [Numeric results and source hashes](../../results/general_benchmarks_evidence_loss/ld-linear-rank-truncation-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-linear-rank-truncation-scheduling.txt)

## LD12-E005 · Confirm the long-context adaptation lead

The equal-budget switching comparison missed its 128-token gate and showed a secondary bank advantage at 256 tokens under the registered switch timing. Reproduce the same three fits and lock 640 new episode identities per condition across the original switch schedule, the later switch schedule and a sharper prior. Use the previously registered phase-128 alignment as the primary 256-token coordinate convention. Require bank-only adaptation to beat the matched SiLU control by at least **0.02 nats**, with a paired interval below zero and favorable signs in at least two fit seeds. Compare native coordinates and test 128, 384 and 512 tokens as secondary endpoints. All comparison arms have the same trainable and stored counts. These are new evaluation cases under the same fitted seeds and data exposure. [Independent horizon and phase evaluation](../../scripts/audit_kam_switch_long_context.py)

### The 256-token advantage replicates only under the position convention

On **640 fresh episodes** from the registered switch distribution, the aligned bank-minus-SiLU difference was **−0.03378 [−0.03839, −0.02900] nats** at 256 tokens and passed the primary gate. Native positions reversed the result to **+0.05512 [0.05090, 0.05925]**. At the aligned endpoint, the late-switch comparison gave **+0.00338 [−0.00346, 0.01023]** and the sharper-prior comparison **−0.04577 [−0.05150, −0.03962]**. At 384 and 512 tokens, all three cohorts favored the bank under phase alignment and favored SiLU in native coordinates. The arms reuse the same three already-fitted checkpoints, each beginning from its architecture's own stationary fit. The new episodes establish fixture replication under those fits. [Cohort, width and phase results](../../results/general_benchmarks_evidence_loss/ld-switch-long-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-switch-long-scheduling.txt)

## LD13-E005 · Measure rank-eight compression on the full 8K corpora

Freeze the same three fitted linear readers and evaluate the rank-eight SVD factors on all WikiText-103 and GovReport targets with the established 8K context and windowing. Match original and compact loss within each source. Require the upper paired loss bound versus the uncompressed linear control to stay within **0.01 nats** on both corpora. Report full dot and the compact parameter count as reference. Run on matching RTX hardware and use the held-out panel rank unchanged. [Complete-corpus compression scorer](../../scripts/eval_kam_rank8_full_corpora.py)

### Rank eight preserves full-corpus quality within the registered margin

On all 8K targets, rank eight scored **6.449** perplexity on WikiText-103 and **6.116** on GovReport. Its paired loss increases versus the uncompressed fitted linear adapters were **0.00294 [0.00281, 0.00308]** and **0.00310 [0.00302, 0.00319] nats**, respectively. Both upper bounds cleared the **0.01-nat** limit with **87.9% fewer stored adapter weights**. On these corpora the rank-eight point estimates remained below full dot. The GovReport estimate exceeded fixed KAM's 6.101. The small adapter shares the 8K causal Llama computation used in the other arms. [Complete results and source hashes](../../results/general_benchmarks_evidence_loss/ld-rank8-full-corpora-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-rank8-full-corpora-scheduling.txt)

## LD13-E006 · Measure model-level prefill after rank-eight compression

Reuse the 24 fixed report windows from the hardware comparison and one previously locked fit seed, 731221. Run three paired passes with randomized mode order on each window at both widths. Use the same RTX and L4 device classes and ordinary Flash backbone forward. Require a median paired wall-time saving of **5%** with lower interval above zero to claim a practical gain. Report peak added allocations relative to resident state, with both variants present for interleaving. Treat the compact checkpoint weight count as a separate calculation. [Paired prefill harness](../../scripts/benchmark_kam_rank8_prefill.py)

### Rank-eight weight savings leave full-model prefill nearly unchanged

The largest paired median wall-time gain was **0.072% [0.037%, 0.099%]** at 4K on RTX PRO 6000. At 8K RTX p50/p95 went from **446.70/447.29 ms** to **446.49/447.07 ms**. L4 p50/p95 went from **2,825.33/2,827.97 ms** to **2,825.61/2,828.15 ms**. The median added peak remained roughly **977 MB** at 8K for both arms. On each device the two adapters were resident during paired timing, and the peak measurement subtracts the resident allocation. These are prefill times conditional on the same one checkpoint and 24 fixed source windows. The frozen backbone has 32 layers, model width 4,096, FFN width 14,336 and 32 query heads grouped over eight key/value heads. Its attention and FFN projections account for **6.979 billion** weight applications per token before attention products. Removing **1.901 million** projection weights from the four adapter sites saves just **0.027%** of that dense projection count. Including causal attention lowers the fraction further. The count provides a model-level explanation for the small measured effect. [Timing and allocations](../../results/general_benchmarks_evidence_loss/ld-rank8-prefill-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-rank8-prefill-scheduling.txt)

## LD06-E008 · Choose the rank-three span on separate activations

Choose the best three-dimensional span for the fitted linear correction's output on **32 WikiText and 32 Python validation windows**, with no task labels used. Compute the correction-output covariance in its existing 64-dimensional orthonormal coordinates, then project onto its three leading eigenvectors. This keeps the original map's action within that fitted span. Compare with isotropic weight-space rank three and the uncompressed fit on the unchanged 512-token and 4K test panels. Require an upper paired regression bound below **0.01 nats** against the uncompressed control and an improvement of at least **0.005 nats** over isotropic rank three with paired upper bound below zero on both 512-token natural domains. Test the spectrum calculation against direct SVD on CPU. [Activation-weighted rank test](../../scripts/audit_kam_activation_weighted_rank.py)

### Activation weighting improves text and leaves the Python failure

The three-dimensional span retained **93.17–99.50%** of the fitted correction energy on the calibration windows. At 512 tokens on WikiText, it reduced loss by **0.01024 [0.00792, 0.01259] nats** versus isotropic rank three. Its regression from uncompressed linear was **0.00703 [0.00464, 0.00954]**. On Python the corresponding uncompressed regression was **0.02051 [0.01170, 0.02985]**, and the weighted-versus-isotropic interval spanned zero. The joint gate failed. At 4K, the weighted span reduced the isotropic regression by about **0.009 nats** on each of WikiText and GovReport. Synthetic arithmetic worsened. Matching correction energy therefore gives one way to improve a rank-limited text reader. Prediction loss varies by domain even when calibration energy is high. [Domain outcomes and calibration spans](../../results/general_benchmarks_evidence_loss/ld-weighted-rank-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-weighted-rank-scheduling.txt)

## LD13-E007 · Extend the linear reader to the original five-task suite

Use the same three linear fits and all original HumanEval, MBPP, GPQA Diamond, MMLU and GSM8K items. Score the same prompts, answer markers, decoding budget, RTX device family and isolated executable grader used for the SiLU comparison. Require every paired lower confidence bound against dot to stay within two percentage points for a joint noninferiority claim. Publish task-wise results and comparisons against fixed KAM separately. [Frozen five-task linear scorer](../../scripts/eval_kam_linear_standard.py)

### HumanEval limits the joint benchmark claim

| Full benchmark | Untouched | Fixed KAM | Full dot | Tokenwise linear | Linear minus dot, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| HumanEval, 164 | 47.56% | 52.03% | 50.00% | 49.80% | −0.20 pts [−3.25, 3.05] |
| MBPP, 500 | 49.20% | 48.33% | 48.93% | 49.07% | +0.13 pts [−1.47, 1.73] |
| GPQA Diamond, 198 | 29.80% | 27.95% | 30.81% | 30.81% | 0.00 pts [−1.85, 1.85] |
| MMLU, 14,042 | 61.19% | 61.40% | 60.57% | 60.73% | +0.16 pts [−0.06, 0.38] |
| GSM8K, 1,319 | 62.55% | 73.36% | 71.49% | 74.20% | +2.70 pts [1.26, 4.14] |

HumanEval's lower interval crossed the two-point loss margin. The same margin passed for the other four tasks. Linear led fixed KAM on GPQA by **2.86 [0.34, 5.72] points** and trailed it on MMLU by **0.67 [0.37, 0.97] points**. The paired item intervals hold the three fit seeds fixed. GSM8K uses the original marked-answer rule. The results support reporting the full-corpus loss reduction and individual task effects. [Decisions and complete numeric score receipt](../../results/general_benchmarks_evidence_loss/ld-linear-standard-summary.json) · [HPG generation and isolated grading](../../results/general_benchmarks_evidence_loss/ld-linear-standard-scheduling.txt)

## LD10-E001 · Separate loss curvature from per-logit curvature

Reuse the three original stationary Markov fit seeds, the exact decoder controls T0 and T1, and learned-bank K1. Compare initialization and the 1,024-update checkpoint in double precision on one fixed fresh batch of eight length-32 episodes. Evaluate empirical cross-entropy on the observed next symbols. Validate the exact Hessian action with symmetric gradient differences requiring identical active support sets. Require relative action error at most **10⁻⁴**. Check the true Hessian and the generalized Gauss–Newton action against explicitly formed matrices on a two-parameter nonlinear fixture. On the saved models, estimate extremal Ritz values with 14 fully reorthogonalized steps and report residuals. Estimate trace using eight fixed Rademacher probes. The small probe panel and two ages are for measurement validation and a local diagnostic, with no optimizer comparison. [CPU curvature diagnostic](../../scripts/audit_kam_markov_curvature.py)

The first derivative check exposed an explicit FP32 norm-reduction cast in the small decoder. Replace only that cast in the diagnostic replay so the analytic derivative and symmetric finite differences refer to the same smooth FP64 operator. Compare the promoted and native replay logits and require a maximum score difference under 10⁻⁵ before measuring curvature. Retain the trained state and original epsilon. The initial invalid finite-difference check was discarded before computing any spectra.

### The bank and shared-backbone control have similar leading Hessian values

Across the 18 checkpoint replays, the largest Hessian-action discrepancy versus active-set-preserving finite differences was **5.1 × 10⁻¹⁰** relative. Normalization promotion moved logits by at most **1.44 × 10⁻⁶**. At 1,024 updates, K1's leading Hessian Ritz values were **9.669, 9.084 and 15.069**. T0 with the identical shared backbone gave **9.670, 9.086 and 15.051**. At the same approximate total parameter count, T1 gave **8.800, 7.762 and 10.723**. All three families had substantial negative Hessian directions. K1's corresponding generalized Gauss–Newton leading values were **7.015, 5.733 and 13.755**. The generalized Gauss–Newton operator measures curvature propagated from cross-entropy in logit space. The Hessian also includes second derivatives of the logits with respect to weights. Trace estimates use eight probes and are descriptive. The measured curvature is conditional on one short held-out batch, two fit ages, fixed routing within a neighborhood, and each model's own parameter coordinates. [Paired Hessian, generalized Gauss–Newton and residual data](../../results/general_benchmarks_evidence_loss/ld-markov-curvature-summary.json)


## LD12-E006 · Validate natural update visibility and size the transfer panel

Use the staged Eurostat feasibility fixture to check the memory intervention before model fitting. Materialize the before, after and sham views from their single request and explicit arrival edits. With the same visible question, require exact agreement between the two-clock index and the independent scan for every view. Measure the complete-history Flash reader on development and use the typed index as an oracle. The learned and matched-record dot arms must receive the same admissible records under a common record budget. A suffix-only model receives byte-identical causal input on the three views. Register memory reset, irrelevant-record replacement and candidate permutation as separate interventions.

An initial data screen counted 156 Eurostat addresses across ten calendar months and 19 countries. The existing Philadelphia Fed catalog adds 56 candidate series–quarter addresses observed from 2023 onward with at least one answer-changing release. Those counts precede exclusion of prior evaluation addresses and construction of independent country, series and time blocks. Keep the existing cases for feasibility and development, check candidate coverage in a separate archive cohort, and freeze an independent primary test only after the development-based sample size is set. [Natural update research plan](RESEARCH_PLAN.md#next-decision-on-learned-updating-with-natural-evidence) · [Staged fixture and oracle hashes](../../results/general_benchmarks_evidence_loss/ld-revision-update-pairs-manifest.json)

### Both exact indexes reproduce the natural revision intervention

The independent scan reproduced all **468** staged before, after and sham reference values. The sorted history and online tree each matched the scan on **12,636** lookups when varying insertion order and crossing the adjacent publication and knowledge cutoffs. An empty rebuild abstained on all **2,808** reset checks. These are typed-memory visibility checks on the feasibility fixture. The scored model inputs, development sizing and independent held-out fit are separate milestones. [Replay harness](../../scripts/audit_kam_revision_update_views.py) · [Exact count and source hashes](../../results/general_benchmarks_evidence_loss/ld-revision-update-visibility.json)

### Freeze the full-history reader on development addresses

Use the 156 feasibility addresses only for development. Test Llama 3 8B Instruct on all three views with chronological or fixed hash-permuted records, plus one question-only presentation per address. Add 12 distractors selected from distinct non-target addresses in the same archived indicator and published by the cutoff. The added distractors and question bytes agree across views. The before-to-after change adds exactly one target release. The before-to-sham change removes exactly one unrelated record. The two history orders contain identical eligible records within each view.

Score exact decimal answers, abstention, paired before/after success and stability under the sham. Use the same decoding parameters and prompt template across conditions. The run sees frozen rendered inputs while the scoring command loads the separate oracle. The primary learned-vs-dot comparison still needs a distinct test panel and sizing from paired development data. [Frozen development manifest](../../results/general_benchmarks_evidence_loss/ld-revision-reader-dev-manifest.json) · [Scoring and input construction](../../scripts/eval_kam_revision_update_reader.py)

### Stage an independent quarterly transfer pool

The Philadelphia Fed snapshot supplies **613** candidate revisions from **12** archived series and **52** observation quarters, from 2013 through 2025. The four series in the earlier Fed benchmark were reserved and excluded. Each candidate has an answer-changing release within four quarters of the observation. A fixed case hash chooses one change per series–observation address. Publication is recorded at quarter granularity, and local arrival moves by one simulated quarter. SQLite and a direct scan agreed on all **1,839** before, after and sham values. Workbook, candidate and oracle hashes are pinned separately. No candidate entered the Llama development run. Only the paired development variance for the actual learned comparison can justify the final sample size. [Official archive and release conventions](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history) · [Workbook eligibility and provenance](../../results/general_benchmarks_evidence_loss/ld-fed-transfer-eligibility.json) · [Sealed candidate manifest](../../results/general_benchmarks_evidence_loss/ld-fed-transfer-candidates-manifest.json) · [Candidate builder](../../scripts/prepare_kam_fed_revision_update_candidates.py)

### Open decimal generation recovers fewer than half of paired revisions

On 156 Eurostat development addresses, full-history Llama got both the before and after values correct on **59/156** chronological presentations and **47/156** hash-permuted presentations. The paired difference was **−7.69 percentage points**, with a country-and-month resampling interval from **−24.55 to +10.49 points**. Sham success was stable on average for the permuted reader. Of the 156 permuted presentations per view, **38** before responses, **13** after responses and **47** sham responses fell outside the strict numeric and abstention format. The question-only control recovered zero pairs. Industrial production and unemployment had different observed success rates. The effect estimate is conditional on one frozen backbone and ten calendar blocks.

At the observed permutation discordance, an independent-case calculation gives **1,116** pairs for a five-point effect at 80% power and two-sided 5% size. This is a rendering-sensitivity calculation. Set the primary learned-versus-dot test size from that comparison's paired development outcomes and report cluster sensitivity separately. [Aggregate strict-reader results](../../results/general_benchmarks_evidence_loss/ld-revision-reader-dev-summary.json) · [Block sensitivity](../../results/general_benchmarks_evidence_loss/ld-revision-reader-dev-blocks.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-revision-reader-dev-scheduling.txt)

### Diagnose whether the reader selects the right record

Hold the development records, dates, numeric values and two presentation orders fixed. Reframe the output as one ID with a separate null option. Assign every visible record a single-token numeric label independent of its value and repeat with all visible labels reversed. Score the logits of available labels and verify both the dated record and copied numeric value against the sealed oracle. This diagnostic changes the output contract and exposes whether exact copy after record selection improves the result. It will also expose remaining candidate and date-selection errors. [Frozen record-label manifest](../../results/general_benchmarks_evidence_loss/ld-revision-record-labels-dev-manifest.json) · [Constrained row selection runner](../../scripts/eval_kam_revision_record_labels.py)

### Reserve older Eurostat vintages for the development fit

The pinned 2021–2024 Eurostat sources contain **788** candidate addresses with changed early and late values before filtering for separate country and date blocks. Distinguish these earlier sources for fitting and calibration from the 2025 rendering diagnostic. Keep the Philadelphia Fed candidate inputs and answers outside fitting. [Eligibility and source hashes](../../results/general_benchmarks_evidence_loss/ld-eurostat-earlier-eligibility.json) · [Eurostat industrial archive](https://ec.europa.eu/eurostat/databrowser/view/ei_is_m_vtg/default/table?lang=en)
