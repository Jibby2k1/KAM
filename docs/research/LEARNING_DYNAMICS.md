# KAM learning dynamics

The November 30 learning-dynamics plan starts here after the [verified aligned-prefill milestone](GOVREPORT_ALIGNED_PREFILL.md#exact-scoring-on-the-32-reserved-reports). The aim is to measure when useful computations form, what the persistent bank contributes, and which parts of its geometry determine the learned ranking at matched exposure.

The current priority is to identify the representation and mechanism behind each effect. Start with exact score and margin decompositions, then intervene on one field while holding the other fixed. Test predictions on generated controls and fresh author evidence. Record system measurements alongside their original experiments. [Current retrieval geometry program](LEARNING_THE_GEOMETRY_OF_RETRIEVAL.md#current-research-priority)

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
| T2 | Legacy contextual [cosine scorer](../../kam/attention.py) with normalized projected queries and keys and no persistent bank | This operator exists in the legacy shell. The matched ModernDecoder projection replacement is a separate control. |
| T3 | Contextual activation after the query projection in a bank-free ModernDecoder | The geometry study's fitted query-only SiLU activation is on the bank router. Add the matched causal context control with unchanged K and V projections. |
| T4 | Contextual activations after both Q and K projections in a bank-free ModernDecoder | Existing frozen-encoder and bank Q/K factorials cover different read paths. Add the causal context control with unchanged values. |
| T5 | Capacity-matched widened SwiGLU in ModernDecoder, plus a fitted four-site [tokenwise SiLU residual](../../scripts/audit_kam_llama_local_mixers.py) on Llama | Widened T1 provides the small-shell capacity comparison. The Llama residual is an exact-parameter comparison at those adapter sites. |
| K2 | Learned supports plus the T3 contextual activation | The crossed intervention remains open on the shared ModernDecoder; K3 applies nonlinearities at a different injection site. |
| K3 | [GeometryRouter](../../scripts/kam_mixed_query_geometry.py) on K1 bank routing, query SiLU and key affine | Twelve geometry cells cross both activation locations and three metrics, with a larger matched widened control. Record raw-dot, normalized-dot and radial variants separately. |
| K4 | Learned supports and an explicitly episode-updated readout | [EpisodicMemory](../../kam/memory/episodic.py) exposes observed bounded writes. The joint causal ridge comparison misses its development gate in every seed, and its held domains remain closed. [Matched K4 study](../../scripts/replay_inputs/joint_prefix_ridge_development/README.md) |

The matched ModernDecoder comparison also implements [product-key and selected-expert MoE residuals](../../scripts/kam_mixed_routed_baselines.py) alongside K1 and T1. Both route and selected-expert controls pass the CPU fixtures. All 20 paired HiPerGator fits completed and independent on-cluster receipt verification passed.

The first smoke tests compare forward logits, all gradients and the first optimizer update with routing summaries enabled and disabled. Save and reload the checkpoint, then check the next loss and update against an uninterrupted run. At a zero gate, the trainable support rows have zero direct gradient. Measure gate gradients and next-step expert gradients separately. Host-side summaries run only when requested by model forward. Direct calls to the route method retain summaries by default. [Route implementation](../../kam/memory/sparse_kam.py) · [Unit fixtures](../../tests/test_learning_dynamics_instrumentation.py) · [Checkpoint smoke runner](../../scripts/kam_learning_dynamics_markov.py)

## LD04-E001 · Statistical induction screen

Generate each episode from an independently sampled 8-state Markov chain with a symmetric Dirichlet prior per transition row. The initial state is uniform. Fit next-token predictions from 64 visible symbols under concentration 0.5. The posterior predictive is the row of prior pseudo-counts plus observed transition counts through the current symbol, normalized over successors. Compute it from the prefix alone. Report uniform, Laplace unigram, Laplace bigram and the true-prior posterior alongside the model. Fit batches and each validation, test and prior-shift cohort use separate deterministic streams and unique generating matrices. [Generator and posterior](../../kam/data/markov_induction.py) · [Analytical and leakage fixtures](../../tests/test_markov_induction.py)

Run three paired fit seeds and four arms. Each uses 1,024 AdamW updates, batch 32 and 2,097,152 targets, with the same learning rate and sample order. The two KAM arms have identical initial state. Retain 30 early and later checkpoints, including optimizer and random states, in HPG storage. Record training throughput, diagnostic time, peak memory, total and active parameter accounting, early gradients, support mass and visitation and validation behavior. Keep FP32 and the GPU family fixed. Training FLOPs are a separate matching dimension.

The primary comparison is K1 versus T1 on mean predictive KL from the true-prior oracle at the last position of 64 observed tokens. Require a **0.01-nat reduction**, upper paired interval below zero and favorable direction in at least two seeds. Secondary comparisons vary context from 8 to 128 and concentration from 0.1 to 2, and report sampled NLL and accuracy. Context 128 exceeds the fit width. Resample paired episodes, and report each fit seed separately. A different learned inference algorithm or a learning phase needs causal interventions and confirmation. [Runner](../../scripts/kam_learning_dynamics_markov.py) · [HPG wrapper](../../slurm/learning_dynamics_markov.sbatch)

## Research tracker

The [claim ledger](LEARNING_DYNAMICS_CLAIMS.md) records the registered decisions and open limits for all 14 work packages. The [current research decisions](LD_RESEARCH_DECISIONS.md) connect the next tests to the observed acquisition, evidence, output and throughput bottlenecks.

| ID | Status | Current evidence or decision |
|---|---|---|
| LD00 | Baseline and exact composed optimizer replay verified across two GPUs | The terminal composition saves **13.7–16.6%** versus stable int64 on L4 and **23.0–27.3%** on RTX. Widened dot remains faster on both. Check broader objective masks next. [L4 full optimizer](../../scripts/replay_inputs/expert_combined_optimizer_graph/README.md) · [RTX replication](../../scripts/replay_inputs/expert_combined_optimizer_rtx/README.md) |
| LD01 | Four-skill transfer, six-skill acquisition and natural byte learning assessed | Five matched six-skill seeds miss the joint width-80 filter and regression gate at equal labels. Clamping the fitted bank barely moves either error. [Six-skill paired metrics](../../scripts/replay_inputs/extended_acquisition_results/README.md) |
| LD02 | Stationary and four-skill causal replays complete | Predictive directions affect delayed copy in both architectures. The matched displacement changes the relative ordering at width 80. Verify causal relevance on a different native operation before a broader representation claim. [Representation intervention](#ld02-e002--trace-and-intervene-on-the-four-skill-representations) |
| LD03 | Coverage, causal reversals and the odd-walk certificate verified | Broader unordered-pair coverage restores delayed generalization in the measured fixture. The 24 fixed-coverage receipt outcomes remain at HiPerGator. The odd-walk proof identifies additive observations exactly. [Formal extension](../../scripts/replay_inputs/modular_odd_walk_lean/README.md) |
| LD04 | Placement mechanism and native evidence interventions tested | The middle-distance retrieval trough is shared. LAMBADA verifies a native within-model content-by-position effect. Standard SciFact rationale scores remain inconclusive and the literal source gate fails. [Natural causal replay](../../scripts/replay_inputs/lambada_normalization_causal/README.md) · [Official SciFact metrics](../../scripts/replay_inputs/scifact_standard_rationale/README.md) |
| LD05 | Span, Q/K factorial and independent key-shaping replication complete | WikiText retains its identity advantage at matched time. The latest contextual Q/K × persistent-bank study misses development competence in all five seed groups. Test whether the frozen read can use an externally supplied correct operand address. [WikiText matched fit](../../scripts/replay_inputs/wikitext_key_direction_replication/README.md) · [Contextual factorial](../../scripts/replay_inputs/contextual_qk_bank_development/README.md) |
| LD06 | Rank, causal replay and temporal support recovery tested | Learned tasks route differently and show small preferred-support deletion effects. The broader CRAN roster qualifies an independent temporal lookup cohort. Begin with typed, retrieval and cutoff-blind controls. [Crates cutoff benchmark](../../scripts/replay_inputs/crates_temporal_cutoff_benchmark/README.md) · [CRAN source gate](../../scripts/replay_inputs/cran_broad_clock_join/README.md) |
| LD07 | Gate, warm-up and bank-specific gradient interventions assessed | Opening gradient access reaches more support rows. The prespecified causal bank-utility gain misses. Require a task where the learned bank changes useful predictions before choosing further gate controls. [Warm-up protocol and decision](#ld07-e002--open-the-gradient-path-at-the-same-starting-function) |
| LD08 | Predictive sensitivity verified with native terminal precision controls | Preserving FP32 terminal logits on actual BF16 operands explains **73.86–80.92%** of the small-radius midpoint gap. Bounded localization passes all six seeds, while the exact recast check misses all six. [Native terminal operands](../../scripts/replay_inputs/fisher_native_terminal_rounding/README.md) |
| LD09 | Interference and fixed-capacity isolation tested | The learned bank misses its original forgetting advantage. Exact value and optimizer-state freezing preserves a fixed generated read. Extend natural retention only with matched acquired gain and verified shared evidence. [Claim ledger](LEARNING_DYNAMICS_CLAIMS.md) |
| LD10 | Matched optimizers, coordinate interventions and scoped convergence audited | The RAdam interaction misses. FP64 function-preserving gauges change directional curvature. The precision decomposition distinguishes odd secants and even midpoint displacement. [Coordinate replay](#ld10-e003--separate-parameter-coordinates-from-model-behavior) · [Lean covariance proof](../../scripts/replay_inputs/fisher_even_odd_lean/README.md) |
| LD11 | Exact order-only curriculum trial complete through development | On the same prime-61 multiset, a certificate-first schedule changes early accuracy by **+3.91** K1 and **−5.06** widened-dot points. Neither primary gain clears its gate. Zero Fourier seed blocks qualify. [Exact schedule and paired decisions](../../scripts/replay_inputs/modular_order_only_curriculum/README.md) |
| LD12 | Typed cutoff execution and joint adaptive learning assessed | Typed retrieval reaches **43/45** at top 64 from **26/45** at 16. Neither joint ridge arm beats its static control. The frozen teacher-feature diagnostic restores a strong prefix gain while calibration disables adaptation for the learned features. [Retained histories](../../scripts/replay_inputs/crates_temporal_cutoff_benchmark/README.md) · [Frozen ridge diagnosis](../../scripts/replay_inputs/frozen_prefix_ridge_diagnostic/README.md) |
| LD13 | Standard scores, corpus transfer and independent systems checks recorded | Matched benchmarks continue to move in both directions. Confirm native causal mechanisms independently and keep their statistical scope visible. [Benchmark scorecard](BENCHMARKS.md) · [Claim ledger](LEARNING_DYNAMICS_CLAIMS.md) |

| Experiment | Run identity | Decision |
|---|---|---|
| LD00-E001 | Local CPU and HPG 53579047 | Six unit fixtures and GPU exact training/checkpoint controls passed. |
| LD00-E002 | HPG 53617329 | Complete. Matched arithmetic leaves an inconclusive association gap and a measured training-time disadvantage. |
| LD00-E003 | HPG 53636454 | All three paired profiles complete with bitwise held-out log probabilities. Graph replay reduced both times and left a 2.12× bank-to-decoder time ratio. |
| LD00/LD06-E004 | HPG 53638121 and 53645869 | All twenty GPU fits completed. The independent CPU receipt check passed, and the aggregate is retained on HiPerGator. |
| LD00-E005 | HPG 53637335 and 53638134 | Isolated allocator and operator audit completed on the retry. K1-only indexed backward is the largest displayed kernel difference. |
| LD00-E006 | HPG 53638376, 53638505 and 53638651 | Both replacement reads cut full training time, and both exceeded the prespecified maximum held-out log-probability change. |
| LD00-E007 | HPG 53639537 | Completed. The flattened adjoint caused tiny early state changes. Later support membership explained much of the measured held-out difference at replayed weights. |
| LD00-E008 | HPG 53640087, 53640414 and 53640834 | Both positive recipes increased disagreement at calibration. All five final tasks passed on-cluster artifact verification. Final scores remain on HPG. |
| LD00-E009 | HPG 53640405 | Completed on an L4. Computing routing statistics only on request improved matched training throughput **22.19×** with bitwise replay parity after 56 updates. |
| LD00/LD01-E011 | HPG 53641003 | All six reference and replay fits completed. CPU-only verifier 53643849 exited successfully and the results checksum passed on HPG. |
| LD00-E012 | CPU fixtures and HPG 53641346 | Exact batched distinct counts reduced explicit L4 diagnostic time from 115.58 to 0.45 ms at 3,072 × four. |
| LD00-E013 | CPU fixtures and HPG 53642247 | Grouped host transfers saved 7.8–10.0% of explicit L4 reporting time relative to the batched-count baseline. |
| LD00-E014 | ARM64 and controlled AMD EPYC CPU replay | Guarded serial selection improved one-thread fits. At two threads on EPYC, the precomputed-index control cleared both timing gates and the serial selector missed. |
| LD00-E015 | CPU-only HPG job 53644359 | The two-worker guard passed exact parity and reduced median step time in four seeds. One seed cleared the full speed gate. |
| LD00-E016 | CPU-only HPG job 53645852 plus ARM64 and signed fit/development replay | A validated short-key prefilter sped up the bounded byte store without changing serialized state or output. |
| LD04-E001 | HPG 53579048 and 53579056 | Twelve complete traces. Continue to causal support and gate tests. |
| LD02/LD06-E001 | HPG 53580807 and 53580808 | Complete. Turning off attention had a large effect and turning off memory missed the causal utility gate. |
| LD07-E002 | HPG 53581517 and 53581518 | Completed. Early gradient access changed measured capability by less than the practical threshold. |
| LD04-E002 | HPG 53582093 and 53582094 | Completed. Count response fell outside the training context window. |
| LD01/LD06-E002 | HPG 53582769, 53582770 and 53582771 | Complete. Both readers gained proficiency. Dot improved more on each of the three held-out streams. |
| LD01-E003 | HPG 53614341 | All 12 fits complete. Learned-bank association missed the 80-token transfer gate. |
| LD01-E004 | Twenty HPG fits and CPU replay 53774977 | Both primary transfer gates miss with full seed uncertainty. The matched learned bank takes 1.283× widened-dot fit time. [Scope and verification](../../scripts/replay_inputs/extended_acquisition_results/README.md) |
| LD01-E005 | Thirty archived TinyStories seed pairs and six HPG CPU reloads | Widened dot had lower next-byte loss at all eight measured validation ages and on the fixed final test in every pair. |
| LD00/LD01-E006 | HPG 53639785 | Three paired timing runs complete. Median throughput was 8,870 fixed-key KAM and 203,707 widened dot labels per second. |
| LD01-E007 | HPG 53640093 and 53640094 | Six fresh 10M-byte fits launched, with seven checkpoints and a paired resume audit. |
| LD04/LD11-E002 | HPG 53616088 | Aligning absolute phase restored delayed copy without changing the 80-token history. |
| LD04/LD11-E003 | HPG 53616463 and 53617312 | All 18 score receipts collected. Both rotary arms passed at 80 tokens. The replay isolated a reduced-precision invariance check. |
| LD04/LD06-E004 | HPG 53632703 and 53632704 | All 20 fits complete. Rotary copy improved in all architectures at width 80. The 112-token KAM advantage and causal utility gates missed. |
| LD04/LD06-E005 | Twenty pinned LD04/LD06-E004 checkpoint replays on CPU | Both readers solved some of the farther mirrored cases. The 112-token KAM advantage missed and gate disabling barely moved it. |
| LD04/LD06-E006 | Ten pinned CPU checkpoint replays | Both readers passed the far-minus-middle rebound and shared a positional trough. Layer-two evidence interventions isolated a mechanism. |
| LD04-E007 | Development and held-out CPU replays of ten pinned models | A shared inference-visible correction restored the 160-token middle band in both architectures and missed the near-band preservation gate. |
| LD04-E008 | Ten pinned CPU model replays on independently generated pairs | Last-layer tail preservation passed the registered rescue and near guardrails across six widths. |
| LD04-E009 | HPG 53638120 | All three MuSiQue placements complete. The trough missed with strict scoring near its floor and large shared slot bias. |
| LD04-E010 | Source-only MuSiQue and 2Wiki feasibility and blinded reviews | Both corpus proposals failed independent-family or answer-support qualification. The model evaluation remains sealed. |
| LD02-E002 | HPG 53616038 | All 12 replays complete. Delayed-copy probe removal hurt both fitted architectures. |
| LD02-E003 | Local CPU, six pinned HPG checkpoints | Fresh cross-model norm-matched copy replay complete. Relative reliance changes with positional setting. |
| LD09/LD11-E004 | HPG 53616767 and 53616768 | All 40 fits complete. Replay passed within width 48 for both architectures and missed at 80. |
| LD11-E005 | HPG 53638384 | All ten guided-order tasks passed on-cluster verification, including matched schedule replay. The final numerical report is stored on HPG. |
| LD08-E003 | Six fixed-key and learned-key fits on CPU | Router perturbations changed selected supports. The output KL effect missed the registered threshold. |
| LD08-E004 | Generated matrix-free Fisher fidelity check | Matrix-free products matched the dense operator. The fixed work budget missed all clear-gap subspace fidelity gates. |
| LD08-E005 | Adaptive Fisher generated confirmation | The solver accepted all six wide-gap cases at high overlap. Exact fallback covered all 18 other cases with separate cost accounting. |
| LD08-E006 | Frozen matched generated checkpoint pair | KAM passed both approximate predictive-KL checks. Dot used exact fallback on both tasks and the two-arm transfer gate missed. |
| LD08-E007 | Early exact fallback on fresh generated operators | The precheck reduced fallback work and preserved all fresh wide-gap approvals. Its width-384 mixed timing missed the full adoption gate. |
| LD08-E008 | Measure transfer through the query and preceding block states | Rotary copy gap and target edit selectivity replicate. The matched equal-norm query localization gate misses. Exact block-state patches implicate both query and prefix paths. |
| LD09/LD11-E006 | Local CPU, six pinned HPG fits | Update-aware ranking often changed the recommended minibatch. Its independent one-step improvement remained uncertain. |
| LD06-E009 | Local CPU, HPG checkpoints | Held-out support deletion, exact route counts and gate disabling complete. |
| LD06-E010 | Local CPU, five paired TinyShakespeare fits | The matched MLP had lower byte NLL in all five seeds. The support-swap effects missed both registered specificity thresholds. |
| LD07-E003 | HPG 53618197 | All 12 fits complete. Greater key-gradient coverage and an exploratory accuracy benefit appeared. Causal utility missed. |
| LD07-E004 | HPG 53639683 | All 25 fits passed on-cluster verification across the five arms and five independent seeds. The final numerical report is stored on HPG. |
| LD05-E008 | HPG 53617166 and 53617167 | All 39 fits complete. Both-SiLU normalized dot missed the registered association threshold. |
| LD04-E003 | HPG 53583373 and 53583374 | Complete. Both readers improved from exact posterior training and missed the 128-token advancement gate. |
| LD08-E001 | HPG 53583941 and 53583942 | Complete. The held-out Fisher sensitivity comparison passed. |
| LD08-E002 | Local CPU, 18 pinned HPG checkpoint files | Exact mixed-skill predictive Fisher, common-gradient check, directional finite differences and held-out perturbations complete. |
| LD06-E003 | HPG 53584418 and 53584419 | Complete. Last-layer reassignment missed the practical gate. Early layers were more sensitive. |
| LD04-E004 | HPG 53585174 and 53585175 | Complete. A common phase shift at 64 tokens raised KL and final-phase alignment missed the transfer gate. |
| LD04-E005 | HPG 53585825 and 53585826 | Complete. Randomized offsets passed both primary gates. Rotary transfer missed. |
| LD06-E004 | HPG 53586243 | Complete. A 32-position limit did not erase half the gap on the natural domains. |
| LD04/LD11-E001 | HPG 53587045 and 53587046 | Complete. Longer supervision improved 128 tokens; both 256-token gates missed. |
| LD09-E001 | HPG 53587105, 53587106 and 53587107 | Complete. One-step interference advantage missed the practical and interval gates. |
| LD09-E002 | Six paired generated expert-retention fits | Fixed isolated writes preserved old logits. Native forgetting showed a large route-by-value interaction and neither attribution dominated. |
| LD09-E003 | Six paired fixed-capacity generated expert fits | Exact value and optimizer-state freezing preserved old behavior with matched new learning. The loss change under a zero-gradient mask reversed when old-state decay was removed. |
| LD06-E005 | HPG 53587569, 53587570 and 53587571 | Complete. Both local controls passed. |
| LD03-E001 | HPG 53587987, 53587988 and 53587989 | All three reference runs passed. |
| LD04-E006 | HPG 53588333 | Complete. The position-only rescue passed in both readers. |
| LD12-E001 | HPG 53589223 and 53589295 | Complete. Prefix-only mixture met its change and retention gates. |
| LD03-E002 | HPG 53589254–53589256 and 53590268–53590269 | Complete. All nine fits memorized the training set, and all missed the held-out threshold. |
| LD13-E001 | HPG 53590342, 53590344, 53590346–53590349 and 53593591 | Five standard scores and both corpora complete. Eight-position dot passed both perplexity gates. |
| LD05/LD06-E006 | HPG 53590966–53590968 | All linear and hybrid fits passed gap recovery. Both banks missed the causal utility threshold. |
| LD13-E002 | HPG 53591500, 53591501 and 53593592 | Exact generated-index path passed on both devices. No practical prefill speedup. |
| LD03-E003 | HPG 53592464–53592466 | All 18 complete. Increasing coverage passed the strict held-out criterion. |
| LD03-E004 | HPG 53636793, 53636794, and 53644890 | All twenty-four fixed-coverage fits through 120k updates completed. The independent CPU receipt check passed, and the aggregate is retained on HiPerGator. |
| LD03-E005 | Generated CPU acquisition and locked Fourier preflight | All six fits memorize; no seed pair reaches the development gate. Final inputs and model intervention stay sealed. |
| LD03-E006 | New common prime-31 split with matched label exposure | The higher-coverage stream leads early and trails late in both architecture means. One of three high-coverage seed pairs qualifies for the two-pair Fourier gate. |
| LD03-E007 | Repetition weighting at a fixed 396-pair roster | Held-out trajectories diverge strongly within some seeds. Both preregistered late improvement gates miss. |
| LD12-E002 | HPG 53592485–53592486 and 53593126–53593127 | All fits complete after CPU write retry. Bank versus frozen 128-token gate passed. |
| LD12-E003 | HPG 53593590 | Complete. The compact CPU state passed numerical and timing criteria. |
| LD13-E003 | HPG 53593991–53593993 | Full HellaSwag complete. SiLU passed the paired two-point guardrail. |
| LD13-E004 | HPG 53594472 and 53594473 | Linear passed the complete 8K perplexity gate on both corpora. |
| LD05-E007 | HPG 53595191 and 53595192 | Optimal-rank threshold failed. Fitted value spans retained only 15–23% of linear-map energy. |
| LD12-E004 | HPG 53595500 and 53595501 | Equal-budget bank missed at 128. The secondary result motivates a fresh longer-context score. |
| LD06-E007 | HPG 53596028 and 53596029 | Rank eight passed. Rank three missed the 512-token quality margin. |
| LD12-E005 | HPG 53596480 and 53596481 | The aligned 256-token result replicated. The native-coordinate comparison reversed. |
| LD12-E007 | HPG 53608891 and 53609551 | Frozen encoding and six matched fits completed. Both heads recovered all 67 calibration pairs in every seed. |
| LD12-E008 | HPG 53609789 and 53610881 | Key caching passed the practical CPU gate. With the same unmasked scorer, norm caching added a smaller gain. |
| LD12-E009 | HPG 53610713 | Radial cleared the average Fed gate and trailed dot in two seeds. Full-history evaluation uses the identical candidate pool. |
| LD12-E010 | HPG 53611652 | Complete. Joint exact record rates ranged from 36.22% to 50.57% across the four Llama presentations. |
| LD12-E011 | HPG 53611621 | Complete. All canonical before-view failures were false abstentions. |
| LD12-E012 | HPG 53612061 | Complete. Diagonal least squares reproduced dense and counted predictions. Fixed forgetting missed retention. |
| LD12-E013 | HPG 53613393 | Complete. No calibrated matcher accepted a supported held-out alias. Lexical ranking still placed 29 of 30 distinct aliases first. |
| LD12-E014 | HPG 53615133 | Complete. Semantic verification rejected all tested unknowns and collisions while retaining five of 24 supported forms. |
| LD12-E015 | HPG 53615587 | Complete. Conditional reset passed recovery and retention on both fresh cohorts. |
| LD12-E016 | HPG 53615700 | Complete. Compact exact reset counts cut state by 71.9% with small HPG CPU timing gains. |
| LD12-E017 | CPU, four disjoint test cohorts | A window-evidence detector passed the slow-drift comparison and missed the joint gate with rapid return. |
| LD12-E018 | CPU, three further disjoint test cohorts | Reactivating four archived count states passed versus the same resets. Stationary counts retained lower immediate return loss. |
| LD12-E019 | CPU, 3,072 new episodes | A causal blend of stationary and archived predictions passed novel, early-return and retention gates. |
| LD12-E020 | CPU, four unused industrial-release series | Typed qualifier matcher recovered 22 of 24 authored aliases and abstained on all 12 controlled negatives. |
| LD12-E021 | Local arm64 and HiPerGator 53638286 and 53638382 | Fused replay matches decisions across nine cases on both CPUs. The HPG retry used hash-verified exact input tokens. |
| LD12-E022 | Two exact local CPU replays, 3,072 held-out Gaussian episodes | The blend passed over stationary regression. The archive alone increased loss on drifting returns. |
| LD12-E023 | Independent matched Gaussian and Student-t replay | Stored snapshots helped exact returns under both noise models and increased early error under drift. The joint gate missed. |
| LD12-E024 | Fresh CPU compatibility-gated replay | The development grid found no passing cutoff. The frozen fallback softened Gaussian drift harm and missed the joint held-out gate. |
| LD12-E025 | ARM64 CPU and HPG AMD EPYC 53640826 | Fusion shrank full forecast buffers and preserved archive decisions on both CPUs. Same-machine wall time improved on EPYC and varied at full batch on ARM64. |
| LD06/LD12-E026 | MDN catalog source audit | The 122-release expansion cleared basic family counts. Coalescing shared upstream sources left too few independent components. Stopped before model fitting. |
| LD12-E027 | Lean state-capacity analysis | Exact per-address recovery on independently varied revision masks implies an exponential number of distinguishable states. |
| LD06/LD12-E028 | Signed Debian Snapshot source pilot | Exact same-query revision controls passed independent oracle checks. The narrow contrib panel had too few independent target families for fitting. |
| LD12-E029 | Lean five-view scoring analysis | A constant old-value answer can score 60% per view. The corresponding joint bound is zero at a common seed and 0.864% with independent draws. |
| LD06/LD12-E030 | Generated persistent revision fixtures | The exact and routed stores agree on all reads under a common bit budget. The first trainable byte-state MLP missed its fit-only correctness check. |
| LD06/LD12-E031 | Signed Debian main source expansion | Registered source gates passed. A separate diagnostic retained 830 evaluation cases with mutually exclusive target and sham families. |
| LD06/LD12-E032 | Debian fit/development codec replay | The fit and development transcripts passed independent replay. A bounded byte store matched the complete typed map on 7,430 views. |
| LD06/LD12-E033 | Key-held-out generated revision baseline | Original and raw append recovered zero complete cases. A typed-conditioned reader reached 29–33 of 64 on the same append state. |
| LD05/LD12-E034 | Signed Debian virtual-package source probe | Provider and source grouping sharply reduced the nominal count of version-change cues. Cues that switched unique providers were rare. |
| LD06/LD12-E035 | Generated revision slot and payload factorization | With an exact slot, isolating payload copy improved generated exact payload recovery. The learned router missed every updated target slot. |
| LD06/LD12-E036 | Fresh generated latest-write and absence comparison | All learned arms recovered the repeated latest writes. All missed exact null routing with unseen near-decoy keys. |
| LD06/LD12-E037 | Fresh generated exact typed address verification | Identity checks removed false presence on unseen near-decoy keys. Exact latest read was faster and recovered more known writes. |
| LD05/LD12-E038 | Signed synopsis source qualification | Literal leakage checks retained 366 fit and 749 development cases. Dependence reduced the capture-disjoint witness counts to 40 and 73. |
| LD06/LD12-E039 | Capture-disjoint source feasibility | The existing registered witness supports five disjoint target-codename blocks. A fixed six-block alternative met the role-set gate and failed the auxiliary-family gate. |
| LD05/LD12-E040 | Local development lexical shortlist | Both exact controls recovered all 749 cases. BM25 and trigram fusion recovered 747 of 749 synthetic reformulations at depth 64 across both dates. |
| LD05/LD12-E041 | Signed English-description body feasibility | The first development pair provided a distinct authored body cue for 163 of 168 joined synopsis cases. |
| LD05/LD12-E042 | Paired authored-body lexical shortlist | BM25 and trigram fusion recovered 83 of 163 authored queries at depth 64, compared with 163 of 163 matched synthetic queries. |
| LD05/LD12-E043 | Frozen Google GTR on the same development shortlist | Hybrid recovered 117/163 at depth 64 and 126/163 at 128. An unbudgeted union still missed 34 cases. |
| LD05/LD12-E044 | Signed as-of candidate metadata | Hybrid gained nine both-date recoveries at depth 64. Cold encoding rose from 51 to 155 seconds. |
| LD05/LD12-E045 | Development ambiguity and associated address absence | Source-defined ambiguity missed its independent family-count gate. Exact alternate-address absence had enough witnesses. |
| LD06/LD12-E046 | Bookworm control-envelope and codec preflight | The cached Sid pair has an authenticated, disjoint Bookworm control. The extended tag preserved old bytes and reads. |
| LD06/LD12-E047 | Cached Sid and signed Bookworm source qualification | The O05 block cleared both early thresholds with 232 role-disjoint cases and 878 allowable background families. |
| LD05/LD12-E048 | Capture-disjoint metadata replication | Hybrid recall at depth 64 recovered nine additional cases on 190 new authored cues, with the same fixed methods. |
| LD06/LD12-E049 | Joint signed source qualification across six blocks | Exactly 128 role pairs and 128 distinct stable background families per block. The audit used source metadata and left the evaluation sealed. |
| LD05/LD13-E050 | Label-free tokenizer-length Metal cache build | Cold encoding fell 48.0% in the first pair. Two ordered rows changed in each ranker, so the exact-order adoption gate failed. |
| LD05/LD12-E051 | Sealed cross-block candidate ceiling | Even the six-list union missed 25/163 and 39/190 cases. A separate proof bounds any deterministic singleton reader that sees the same normalized cue. |
| LD05/LD12-E052 | Frozen store-local address scout | At depth 64, lexical metadata recovered 158/163 and 181/190. At depth one it recovered 83/163 and 109/190. The store is part of the observation. |
| LD05/LD12-E053 | Store membership shortcut audit | A cue-free inverse-membership frequency score placed the intended address first across both dates for 83/163 and 97/190. |
| LD05/LD12-E054 | Balanced opposing cues on identical stores | Metadata lexical scored exact joint rank-one 21/81 and 35/80. Every cue-invariant control scored zero. |
| LD12/LD13-E055 | Six-block design sensitivity | Model-based power for a ten-point effect was 44.55% under correlation 0.01 at 128 pairs per block. |
| LD06/LD12-E056 | Recoalesced signed development ambiguity controls | Temporal duplicate wording tops out at one case and temporal alias ambiguity at zero. Exact typed absence has adequate source support. |
| LD05/LD13-E057 | Exact shape-matched Metal candidate-cache update | Candidate rebuild saved 29.9% and 44.7%, preserving all later candidate vectors and all ordered top-128 queries in both pairs. |
| LD06/LD12-E058 | Independent registry source options for typed aliases | MDN development releases yield zero changing multi-owner typed aliases. GLEIF dated metadata qualifies archive discovery and leaves issuer provenance and bytes unresolved. |
| LD05/LD12-E059 | Frozen GTR on shared-store opposing cues | Dense recovered 58/81 and 51/80 strict pairs, versus lexical 21/81 and 35/80. Transfer gain shrank on the later development block. |
| LD05/LD13-E060 | Preserve ordered ties with partial corpus ranking | Zero mismatches on 1,494 generated comparisons and 652 signed-development requests. Complete CPU ranking after query encoding saved 18.5–20.1%. |
| LD05/LD13-E061 | Discovery-selected lexical-to-dense cascade | The later call rate fell to 31.9% and strict success to 45/80, below the locked five-point retention margin. |
| LD06/LD12-E062 | Wikimedia revision metadata feasibility | Ten of twelve pages supplied complete date pairs, with seven source-byte changes. The later block missed its completeness floor. |
| LD05/LD13-E063 | Generated ranking crossover and constant-score guard | Size-aware dispatch matched 2,292 ordered outputs. The revised constant-score guard removed the observed all-tie slowdown under the fixed grid. |
| LD05/LD10-E064 | Generated SiLU binding scale and zero-start intervention | Target gradient scales differed by parameter path. Explicit quartet summation removed AdamW learning from a nominally stationary start. |
| LD05/LD13-E065 | Exact batch-one query embedding cache on Metal | 509 of 724 repeated requests hit. Time fell 70.5% across three exact replays. |
| LD06/LD12-E066 | Wikimedia age-prefiltered dated source | Both disjoint blocks reached 6/6 complete metadata pairs. Source byte changes were qualified; link membership was unscored. |
| LD05/LD10-E067 | Generated SiLU numerical accumulation audit | Delaying loss normalization restored exact zero on all 96 matched FP32 and FP64 cases. |
| LD05/LD11-E068 | Reorder the same generated binding views | Complete quartets stay at zero. Label-balanced individual shuffling provides a nonzero gradient and restores strict AdamW binding. |
| LD06/LD12-E069 | Wikimedia named-group literal source audit | All 20 pinned bodies verified. Only one panel pair had complete qualifying sections, with zero strict membership transitions. |
| LD05/LD12-E070 | GTR source-family influence | Removing the largest component left positive gains on small remaining samples. Both full-panel conditional intervals included zero. |
| LD06/LD12-E071 | Wikimedia literal lead-list source | Two dated pairs qualified, one with a literal addition. Both independent membership gates missed. |
| LD05/LD10-E072 | Generated query-versus-key cue placement | Raw affine dot binds split cues; SiLU on the cue-bearing side solves colocated cues. Affine cosine also binds key-side cues through candidate-specific denominators. |
| LD05/LD13-E073 | Cached normalized keys and order fidelity | Pre-scaling changes 2,556 ordered outputs on generated panels. The guarded path preserves all orders and misses the latency gate. |
| LD05/LD10-E074 | Binding with unseen local cue directions | Concatenated-anchor SiLU transfers within trained coordinates and fails on an orthogonal coordinate support. An explicit local dot feature transfers in all six seeds. |
| LD05/LD12-E075 | Literal text-anchor census on original fitting queries | All 768 groups expose the literal anchors. A clause-and-distance rule solves 575 and misses the registered 85% floor. |
| LD12-E076 | USGS creation-order and public-date source audit | Superseded origin metadata is accessible. One of four blocks qualifies for a natural change/control pair, and first-public visibility is unverified. |
| LD05/LD10-E077 | Angular abstention with bounded anchor errors | Angular margins certify 97.53% in the registered isotropic cell versus 69.53% with the direct Cauchy bound, with zero wrong certified choices in the grid. |
| LD05/LD13-E078 | Algebraic angular ranking and fused CPU statistics | The operator saves 71–72%. Ready-embedding speed passes the four-cell gate only with joint dot/norm accumulation. |
| LD12-E079 | SEC, ALFRED, and TimeQA source eligibility | SEC is access-blocked, ALFRED terms stop data acquisition, and TimeQA revisions are outside the already studied validity-time treatment. |
| LD05/LD10-E080 | Grouped and repeated anchor calibration | Four observations give 96.51% complete family containment and 84.19% nominal acceptance. A shared wrong anchor gives 20.61% errors among acceptances. |
| LD13-E081 | Exact Mathlib proof-premise source assembly | The follow-up supplies 23 role-disjoint eight-candidate banks across three files. One file has only two and misses the three-per-family gate. |
| LD05/LD13-E082 | Metal anchor certificate with returned decisions | The largest device-ready 64-dimensional cell is 29.9% faster. Host-ready Metal loses at every tested shape. Both complete paths miss the gate. |
| LD05/LD13-E083 | Exact ordered partial ranking on HiPerGator AMD | All 1,494 generated results match. The fused ranking stage saves 90.14–90.95% against full sorting on the two generated batches. |
| LD13-E084 | Blinded Mathlib statement retrieval pilot | Both lexical baselines give 10/19 at rank one and 15/19 at rank three. Scores are descriptive across two source files. A new three-file geometry check again misses the per-file floor. |
| LD12-E085 | Older Mathlib tag-order alias source | The three fixed blocks supply zero, zero and one valid change/control pair at most. The source floor misses in all three. |
| LD05/LD13-E086 | Natural FewRel role-binding source | Three relation families furnish 1,142 opposite-order pairs. A separate single-property kinship source has 311. No reader score is included. |
| LD05/LD13-E087 | Matched natural role binding across FewRel families | Strict pairs give 41.59% affine and 40.15% SiLU on both sides. Separate development scaling reverses the raw NLL advantage. |
| LD05/LD10-E088 | Repeated anchors plus known-sign controls | Three of four valid controls fix the tested shared sign failure despite correlated errors. A shared wrong control reference defeats both methods. |
| LD05/LD13-E089 | Exact batched Metal rank versus persistent CPU workers | Eight-query Metal beats the serial CPU at two corpus widths. Four workers beat Metal there, including with device-resident scores. |
| LD05/LD13-E090 | Exact parallel ranking with fresh signed requests | Full request parallelism saves 50.8% and 49.4% after query encoding, with exact order. Selector-only parallelism saves at most 1.9% on the same full stage. |
| LD05/LD13-E091 | Scientific relation source qualification | MuLMS supplies 12 article-disjoint mixed-type pairs. All same-type pairs belong to one family, so the three-family type-controlled gate fails. |
| LD05/LD13-E092 | Frozen FewRel reader and matched prefix reuse | SmolLM2 solves 0/96 exact pairs. Prefix reuse matches all 3,072 A/B logits. The independent warmed panel saves 45.2% wall time and uses 45.0% more incremental peak. |
| LD05/LD06-E093 | Query-span intervention on frozen natural fits | Held-out relation features put 43–63% of energy outside the fit span. Removing the descriptor raises strict EM to 43.15% affine and 43.62% both-SiLU on the reused panel. |
| LD05/LD13-E094 | Explicit semantic role prompts on generated canaries | Pooled pair scores are 0/10 generic, 2/10 explicit role and 1/10 complete assignment. All fixed prompts miss the generated gate. |
| LD05/LD13-E095 | Human eRST source with article-disjoint opposite roles | Twelve pairs across cause, condition and evidence qualify. Marker-free condition cannot reach the four-pair family floor. |
| LD05/LD06-E096 | Matched semantic query, shuffled descriptor and constant refits | Semantic affine gains 0.50 points with an interval spanning zero. Refitted constant query reaches 45.64% on the reused panel. |
| LD05/LD13-E097 | Blinded human eRST marker diagnostic | Fixed marker rules solve 3/12 literal pairs and 0/5 fully masked pairs. All seven unchanged source controls preserve scores. |
| LD05/LD13-E098 | Allocate only the appended MLX cache span | Fresh warmed quartets match every answer logit. Repetition-free append cuts incremental peak 40.6% and time 4.8% versus the previous prefix branch. |
| LD05/LD13-E099 | Native and controlled English voice-source capacity | Natural GUM capacity is eight same-genre pairs versus twelve required. A separate witnessed controlled clause scan admits no transforms. |
| LD05/LD13-E100 | Frozen SmolLM3 with explicit natural roles | Primary complete pooled accuracy rises from 0/48 generic to 31/48 explicit and 21/48 assignment. The explicit arm solves zero strict unpooled primary pairs. |
| LD05/LD13-E101 | Retrospective test of fewer mirrored views | Best explicit two-view result is 30/48 versus 31/48 with four. The paired interval misses the five-point preservation rule. |
| LD09/LD12-E102 | Recorded Wikidata history and partially observed ownership | Verify 28 dual projections. All three original complete groups miss strict one-to-two. Separate lineage evidence changes the apparent X one-to-two to one-to-three. |
| LD09/LD12-E103 | Independent film title sources at two fixed dates | Four of five frozen groups qualify for typed recorded ownership. One remains unresolved. |
| LD05/LD13-E104 | Scope bitwise and decision-level prefix parity separately | Generated batch-shape crossover fails raw-output admission. A fresh choice-only experiment preserves all logged decisions and clears three of six practical cells. |
| LD05/LD13-E105 | Matched generated voice and event-role binding | Both-SiLU completes 48/48 long conflicting units per seed, affine 0/48. With the target record externally marked, key-SiLU alone suffices. |
| LD09/LD12-E106 | Execute typed film-title transitions chronologically | Exact owner set matches 18/18 reads. Each stale and last-writer control misses all four paired changes. |
| LD05/LD13-E107 | Swap the valid event key with the context held fixed | Frozen both-SiLU predicts the same answer after all 192 required flips per seed. The exact key mask restores 192/192 with the same weights. |
| LD05/LD13-E108 | DocRED same-type directional source census | Construct 24 kinship, 24 containment and four organization pairs. Blind review admits 3/8, 1/8 and 0/4 complete direct witness pairs, missing the gate. |
| LD05/LD13-E109 | Run real two- and four-view batches on fresh FewRel | Fixed two yields 147/288 versus 163/288. Adaptive preserves all 576 reference source decisions and saves 6.16% of views, below the 20% floor. |
| LD05/LD11/LD13-E110 | Balance valid key swaps during fitting | Same-architecture matched training restores 48/48 strict held-out groups per seed versus 0/48 on canonical supervision. Invalid keys still require a separate guard. |
| LD05/LD13-E111 | Separate names from sentence context in SmolLM3 | Intact 37/72, masked names 24/72, names only 43/72. Anonymization hurts. The intact-context advantage gate misses. |
| LD05/LD13-E112 | Check exactly two DocRED evidence sentences | Three-family capacity 13/38/1. A split-endpoint two-family review confirms 2/8 kinship and 1/8 containment, missing the witness floor. |
| LD05/LD13-E113 | Predict frozen failure from repeated distractor scores | All 10 reachable predicted crossings through 256 records verified in both layouts. No refit. |
| LD05/LD11-E114 | Vary the dose of balanced address supervision | 6.25% changed row exposures solves ordinary lengths across seeds. 12.5% is the first tested dose with all 12 valid stress panels exact. |
| LD00/LD01/LD05-E115 | Cross contextual Q/K geometry in the small decoder | 21 matched fits. Q-only changes width-80 association by +0.07 points in both strata, with one favorable seed and intervals spanning zero. |
| LD05/LD13-E116 | Replicate sentence-context control on frozen HPG Llama | Intact 58/72, masked 45/72, names only 44/72. Paired positive context effect, substantially larger than SmolLM3 on these same cases. |
| LD05/LD13-E117 | Share the common prompt across four natural views | Apple M5 one-shot prefix reuse saves 54.5% elapsed and 58.0% incremental peak versus full batching with 864/864 exact timed logits. |
| LD04/LD05-E118 | Separate absolute position from width on fresh copy episodes | With width-80 tokens held fixed, shifting all positions by −32 restores 9.18 points of the two-sided SiLU advantage [4.66, 14.19], positive in all three seeds. |
| LD05/LD13-E119 | Qualify a second native directional relation corpus | SemEval-2010 supplies 48 matched opposite-direction pairs across four fixed relations and 96 distinct observable source components. Model transfer is a separate test. |
| LD04/LD05-E120 | Localize the position shift to four token groups | A fresh 16-condition test recovers 11.56 points for the full shift. Event-only recovers 6.97. Event and other prior positions pass the omission gates. |
| LD05/LD13-E121 | Test remaining SemEval fit and development capacity | The balanced caps after excluding the frozen test components are 36/0/44/11 per direction against a floor of 28. Stop before fitting. |
| LD05/LD12-E122 | Qualify Retrosheet same-team changes across game slots | Across four fixed years, 48 official same-team doubleheaders change winner and 32 matched controls retain it. Independent inning sums confirm all 938 eligible game signs. |
| LD04/LD05-E123 | Train additive versus post-SiLU rotary positions on fixed copy delays | Rotary is invariant at both held-out offsets and leads width-80 known codes by 25–26 points. It misses novel-code transfer and short-known noninferiority. |
| LD05/LD13-E124 | Replicate explicit context use on SemEval-2010 | Llama intact 28/48 versus 21/48 mentions only, passing the context-use gate. SmolLM3 intact 16/48 versus 10/48 misses. |
| LD05/LD13-E125 | Replicate the four-view cache test on NVIDIA | Expand reduces paired time 10.3% and raises paired incremental peak 47.4% versus full. It preserves all pooled decisions but only 336/864 raw logits. |
| LD04/LD05-E126 | Look for consistent lag fallback on fixed inputs | A known-coupling qualification misses in both arms. Descriptively, the dominant wrong known lag shares the low digit in 48/48 selections. |
| LD04/LD05-E127 | Learn copy addresses from noisy answer tokens under an additive code | An explicit median of observed rectangles recovers all eight held addresses in all 256 streams at the registered dose. The common categorical fallback recovers none jointly. |
| LD05/LD13-E128 | Verify native context dependence with tokens and positions fixed | Hiding unmarked SemEval sentence keys lowers Llama strict pair exactness from 28/48 to 14/48. Stock bridge and hidden-ID mutation both match 768/768 logits. |
| LD01/LD07-E129 | Match retrieval width schedules for factored copy addresses | Starting broad and sharpening reaches all eight new addresses in 37/96 streams versus 0/96 at fixed narrow or wide. Direct completion reaches 96/96. |
| LD01/LD07-E130 | Cross the same schedule with answer log loss | On fresh streams, broad-to-narrow log loss recovers all new addresses in 95/96 versus 0/96 fixed, and improves conditional answer PPL from 24.869 to 2.042. |
| LD06/LD12-E131 | Qualify issued NHC forecasts at a fixed valid time | The corrected-format source check passes 3/4 blocks and yields five independent changed–stable matches. Issuer times are directly checked. |
| LD04/LD05-E132 | Cross digit order with direct or neutral final query | Descriptive digit preference follows the terminal position in direct arms. Only one of four layouts qualifies for the registered mechanism decision. |
| LD00/LD13-E133 | Compute only A/B scores after unchanged NVIDIA full prefill | Paired elapsed 0.982× and all decisions stable. Raw 783/864 and the 2% timing floor miss strict adoption. |
| LD06/LD12/LD13-E134 | Switch the exact slot on held real Retrosheet records | Untouched Llama, matched KAM/dot, and SmolLM3 each get 0/12 complete reversals. CUDA rejects zero absent/ambiguous cases and SmolLM3 rejects all valid cases. |
| LD06/LD12-E135 | Expand held-out issued forecast chronology | The fixed 2009–2020 source audit qualifies all eight held-out blocks and 27 matched pairs. Its independent fit reserve misses, so qualify frozen inference only. |
| LD01/LD07-E136 | Scale the factored schedule to 64 correlated candidates | Scheduled loss improves and all16 exact rises to 13/48, but all three absolute quality floors and both direct-comparison gates miss. |
| LD04/LD05-E137 | Try matched extra training for neutral layout competence | Both direct conditions pass after 2,048 steps. Neither neutral condition improves beyond the frozen competence envelope. Stop before held-code scoring. |
| LD06/LD12-E138 | Separate selection from score comparison on Retrosheet | Exact one-line selection remains 0/12. A secondary runs-only presentation reaches 6/12 with the same frozen SmolLM3. |
| LD05/LD13-E139 | Qualify native DROP literal yardage for operand masking | Zero of 64 development and zero of 192 confirmation components qualify. No model or operand masking run. |
| LD06/LD12-E140 | Qualify typed changes in GovInfo bill editions | All 96 editions verify. The fixed USD leaf rule gives seven stable pairs and zero changed. Stop before reader inputs. |
| LD01/LD07-E141 | Separate finite normalization and correlated neighbors | Virtual support passes 64 population checks and misses all empirical boundary-rescue and direction gates. Direct completion remains exact. |
| LD06/LD12-E142 | Build a frozen issuer-cutoff comparison for wind and support | The exact oracle reproduces all 928 views, including 864 held-out views across eight blocks. |
| LD06/LD12/LD13-E143 | Score frozen readers on issuance changes | All eight frozen readers get 0/27 changed strict joint. The typed reference gets 27/27 changed and 27/27 stable; stable values alone can remain correct. |
| LD05/LD13-E144 | Compare matched readers on full DROP passages | Native scalar DROP exact match is 0.26% for KAM and dot and 0% for untouched Llama. Formatting and cap rates limit inference at the floor. |
| LD13-E145 | Check article disjointness of the official TabFact Test-small split | The 298 tables are table-ID disjoint. Metadata shows 143 shared article keys with publisher train or validation and 17 missing article bindings. The page-disjoint experiment stops at metadata. |
| LD05/LD13-E146 | Qualify authored VitaminC-revision evidence flips | Both evidence sides are witnessed for 576 selected pairs. Public page metadata shows five prior-reservation collisions and incomplete resolution. Stop before prompts. |
| LD06/LD12-E147 | Cross exact storm filtering and visible timestamp normalization | Four renderings pass source and oracle checks. Untouched Llama misses the generated preregistered competence floor and batch margin criterion. Natural outcomes remain unopened. |
| LD06/LD12/LD13-E148 | Measure numeric and support capacity under a shared row cap | On 192 archived 40-record histories, optimal numeric recovery at cap eight is 100% and citations for that selector are 7.79%. CPU optimizer matches all checked values and selected rows. |
| LD05/LD13-E149 | Score the author’s complete TabFact Test-small table roster | Historical pooled accuracy 58.54% untouched, 62.63% KAM, 63.29% dot. Width-stratified timing admission ran the same held comparison after an initial budget stop. |
| LD06/LD12/LD13-E150 | Replicate the retention comparison on Eurostat vintages | Eight rows recover 99.26% of values and 11.97% of original editions. Exact all-cutoff retention succeeds for 157/192 histories at that budget. |
| LD05/LD13-E151 | Resolve canonical Wikipedia identities before VitaminC pairing | Official metadata transport completes, but 22,589 folded prior reservation titles remain unresolved. Stop before any new prompt. Local replay recovers the original spellings for a separate metadata-first pass. |
| LD05/LD13-E152 | Audit signed numerical answers in sealed DROP continuations | Unique-number extraction recovers 10.16% untouched, 11.33% KAM, 15.49% dot. Most recovered correct outputs end at EOS. A fresh matched prompt test remains separate. |
| LD05/LD13-E153 | Cross answer wording and effective decode cap on fresh DROP | Number-only exact match is 49.22% untouched, 48.70% KAM, and 47.92% dot. Wording clears its gate and cap extension changes no exact matches. |
| LD06/LD12/LD13-E156 | Measure retention under independent simulated arrival lags | At lag eight, one-clock compression loses 6.85 and 7.55 supported accuracy points. Exact two-clock retention restores all outcomes and misses the three-row amplitude criterion. |
| LD09-E004 | Unused QASPER swap source census | Under the old edit rule at most 42 unused papers remain, against 56 independent papers required. |
| LD09-E005 | Independent ContractNLI evidence geometry | Whole equal-length donor spans supplied 34 source families. Up to eight untouched neighboring tokens yielded 292 families and cleared the source geometry floor. |
| LD09-E006 | Blinded ContractNLI excerpt feasibility | No family cleared the witness and both donor checks under two separate automated reviews. |
| LD09-E007 | ContractNLI donor qualifier exclusion | Matching exact donor padding retains 413 of 667 rows and supplies only three contradiction replacements. |
| LD09-E008 | ContractNLI matched context geometry | Both added-context doses retained seven of eight families, leaving three complete entailment–contradiction strata. |
| LD09-E009 | Fresh joint ContractNLI geometry | Exact symmetric +8 qualified 127 fixed-pair rows and four disjoint matched hypotheses for a fresh blind sample. |
| LD09-E010 | Fresh blinded ContractNLI local screen | Two of eight families pass, both entailment. Neither reviewer confirms any local contradiction witness. |
| LD09-E011 | Two overlapping fixed expert reads | At seven of eight shared values, preserving the old scalar in a projected update took 23 steps versus 44 with frozen addresses. |
| LD09-E012 | Fixed-read projection beyond observed examples | Projected updates preserve in-span reads. Partial spans allow drift on fresh old reads sharing the same addresses. |
| LD09-E013 | Certified old-read drift budget | With a 0.01 cap on every old uniform read, the blend saves zero median updates against freezing in all tested ranks. |
| LD09-E014 | Minimum-norm all-read protection | At cap 0.05, the certified optimum and the blend both take 40 median steps. A sharp relaxed bound rules out a five-step gain over freezing. |
| LD09-E015 | Independent HealthVer publisher-train source | Human labels supply many refutations. Exact-width opposing/donor groups are empty, and report independence cannot be checked. |
| LD09-E016 | NLI4CT train annotation geometry | 128 exact equal-line opposing pairs share the same gold source context. Zero exact matched-query opposite pairs point to distinct context. |
| LD09-E017 | NLI4CT train-exclusive report boundary | Eight candidate families are frozen. The inspected source scope does not verify report ownership by split. No report payload is opened. |
| LD09-E018 | Moving protected old-read coefficients | Protecting current old reads still lets the historical score drift. Joint historical and live correction preserves the original score and substantially slows new acquisition. |
| LD09-E019 | AVeriTeC publisher train conflict provenance | 69 conflict rows have paired extractive answer sources and matching archive metadata. Only one matched-query temporal family qualifies. |
| LD09-E020 | AVeriTeC exact source-host capacity | Matching on selected hosts, pages, and claim components gives 49 mutually disjoint candidate families. A stricter all-cited-source rule leaves 43. |
| LD09-E021 | Eight fixed AVeriTeC source identity and date checks | None of the eight pairs verifies both fixed sources at the requisite scope. All remain pending before payload or scoring. |
| LD10-E008 | Orthogonal fixed reads and joint convergence | Lean gives exact cross-effects and exposure-count invariance, plus joint convergence under stable single-read steps and unbounded realized exposure. |
| LD10-E009 | Protected-span drift proof | Lean verifies exact preservation inside the span and a sharp bound on unseen drift from the uncovered coefficient component. |
| LD10-E010 | Worst-case uniform read drift and address overlap | The extreme k-subsets attain the sharp cap. When old displacements sum to zero, a single new address sharply bounds the shared contribution. |
| LD10-E011 | Dynamic read-drift telescopes | Exact formulas isolate historical drift from read movement. A two-step switch preserves each current protected score while increasing both endpoints by one. |
| LD10-E012 | Convergence under a moving protected span | The exact new residual product is controlled by cumulative effective steps. A uniform no-full-correction gap permits a positive floor for bounded accumulation. |
| LD10-E013 | Convergent scalar with divergent values | A two-coordinate harmonic schedule gives vanishing new residual and growing orthogonal values under exact current-read protection. |
| LD10-E014 | Penalty and rotating update direction | The same effective step strengths produce a positive error floor with a monotone rotation and full convergence with alternating transverse signs in the constructed quadratic. |
| LD10-E015 | Finite residual floor for a monotone projected tail | Lean proves a positive bound from a finite restart under fixed-slope conservation, bounded values and a slope below the specified threshold. |
| LD10-E016 | Orientation recovery from fixed known-sign controls | Arbitrarily many unanchored repeats leave sign ambiguous. A strict majority bounded by its pointwise margins identifies the orientation with arbitrary dependence. |
| LD10-E017 | Positive scaling and logistic loss | Lean verifies exact rank invariance and loss convexity. A two-observation counterexample gives strictly lower NLL at lower accuracy. |
| LD10-E018 | Training-query span identifiability | Lean proves exactly where the unrestricted first-layer output is determined, sharp off-span nonuniqueness, a norm bound, and a diagonal-preconditioner example. |
| LD10-E019 | Approximate training-span transfer | Lean isolates coefficient leverage from uncovered query error. Exact near-collinear fit changes can be arbitrarily small while an in-span test changes by one. |
| LD10-E020 | Exact shared-prefix work and break-even | Lean computes causal and tokenwise work savings for ragged suffixes and proves least prefix threshold under fixed weighted costs and overhead. |


| LD10-E021 | Partial temporal ownership across two cutoffs | Lean characterizes absence, singleton, ambiguity and exact membership change under admissible completions. |
| LD10-E022 | Aligned two-by-two role and layout pooling | Lean verifies the interaction gate for two diagonals and constructs indistinguishable two-view inputs with opposite full means. |

| LD10-E023 | Adaptive two-view decision certificate | A strict initial margin above a valid paired error bound preserves its decision. A staged fallback needs its own numeric checks. |
| LD10-E024 | Supplied key and voice binding | Lean verifies cue cancellation, exact feature products, and a sharp condition for both correct addresses with shared distractor contributions. |

| LD10-E025 | Logistic loss on balanced valid-address swaps | At fixed address contrast, the unique optimal shared score is zero. At fixed shared score, increasing address contrast lowers loss. |

| LD10-E026 | Repeated distractor sign and confidence cutoffs | Lean verifies the exact count crossing and earlier nominal confidence threshold under a fixed per-record contribution. |
| LD10-E027 | Check absolute-phase invariance for additive positions | Lean identifies the content–position terms left by a common shift, with a sine/cosine counterexample and a coordinate-SiLU obstruction. |
| LD10-E028 | Verify all-layer key-mask noninterference | Visible states remain equal if their predecessors stay visible at every layer. A two-layer relay defeats a mask used only at the readout. |
| LD10-E029 | Verify the order of SiLU and rotary positions | SiLU before the rotation preserves common-shift invariance. Coordinate SiLU after rotation can break it. A radial scalar gate commutes with rotation. |
| LD10-E030 | Bound exact rotary addressing and softmax concentration | A supplied integer offset has unique maximum in the registered non-aliased range. A neighboring key gives the sharp margin and an upper cap on softmax weight. |
| LD10-E031 | Prove which delay combinations are identified by observed cells | Every held two-digit delay has a complete three-corner rectangle under an additive code. The sharp error factor is three. Unrestricted tables can vary unseen values. |
| LD10-E032 | Verify noisy answer mass and a symmetric softmax optimum | Expected answer mass varies with target weight according to the match-rate gap. A symmetric candidate denominator has its unique minimum at the target center under the named strength conditions. |
| LD10-E033 | Verify issuer cutoffs and stable answer/support separation | The newest eligible of two ordered displayed editions is exact. A stable payload may remain right after the selected support must switch. |
| LD10-E034 | Verify the sharp size of a shared historical shortlist | The union of the distinct support winners is both necessary and sufficient under immutable typed metadata and priorities. |
| LD10-E035 | Verify the sharp original-row budget for exact payloads | On one dense cutoff history, every equal-payload run start is necessary and sufficient. Repeated values after intervening changes require a fresh row. |
| LD10-E036 | Verify cutoff score continuity and finite-grid margins | Continuous strict switching requires a boundary tie. A discrete hinge gives a uniform positive margin when its guard clears the clock width. |
| LD10-E037 | Verify the sharp shared subset when publication and arrival differ | The required rows are those that change the full previous issue-prefix payload for some eligible arrival cutoff. Monotone arrival recovers the one-clock result. |

| LD13-E005 | HPG 53596807 and 53596808 | Rank eight passed the full 8K quality margin on both corpora. |
| LD13-E006 | HPG 53597714 and 53597715 | Both devices complete. Paired full-model prefill changed by under 0.1%. |
| LD06-E008 | HPG 53599171 and 53599172 | Activation weighting helped prose and missed the paired Python quality gate. |
| LD13-E007 | HPG 53599761–53599763 | All five complete. Linear passed four individual dot margins and missed the joint margin at HumanEval. |
| LD10-E001 | Local CPU, HPG-trained snapshots | All 18 finite-difference checks passed. Late leading Hessian values are close for K1 and the shared-backbone control. |
| LD10-E002 | HPG 53632946, 53632947, 53632952–53632954 | Development selected both rates before all 20 held-out fits. The prespecified architecture-by-optimizer interaction missed. |
| LD10-E003 | Ten pinned CPU fit replays, seven Lean theorems | Behavior-preserving parameter changes preserved outputs and changed directional curvature. |
| LD10-E004 | Eighteen pinned CPU checkpoint replays | Fresh paired batches measured gradient noise and same-input route turnover. |
| LD10-E005 | Fixed-read least-squares convergence and affine route certificate | Eleven Lean theorems verify exact contraction and the finite-horizon support certificate under a nonoscillating gradient step. |
| LD10-E006 | Independent generated trajectory checks | Exact endpoint tests classified all 288 nonoscillating cases. An unchecked endpoint rule falsely certified 75 oscillating cells. |
| LD10-E007 | Lean signed-step extension | Steps zero and one exactly certify strict all-time affine separation under the specified nonpositive residual shrink factor. |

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

### Dot reaches sustained validation gains earlier

Replayed the six signed training receipts. A crossing required three consecutive scheduled checkpoints above a common improvement target. The first of those checkpoints is the reported age. The audit varied the target from **0.02 to 0.10 nats** and from **25% to 75%** of the paired dot validation endpoint. Dot crossed earlier in all **54** combinations of seed, domain and threshold, including four censored KAM comparisons at the 75% target. At 0.05 nats, dot reached the target at **8 updates** on arithmetic and **16** on both natural streams. The fixed bank reached it at **16** on arithmetic, **48** on WikiText and **48–64** on Python. Each update used **4,096** shared labeled targets. Reported training durations across the six fits were **158.4–160.4 seconds** on the same GPU family.

The dot advantage in update-weighted average NLL gain was **0.085** on WikiText, **0.043** on Python and **0.281** on arithmetic. Logarithmic weighting preserved the direction, and the window-bootstrap intervals stayed positive. At half of the paired dot endpoint, the between-domain ordering varied by seed and reader. Absolute target thresholds and per-domain relative thresholds therefore support different statements about ordering. These are validation domain losses on fixed windows. A matched battery of individual skills is a separate test. [Sustained thresholds and paired window intervals](../../results/general_benchmarks_evidence_loss/ld-llama-acquisition-summary.json) · [Replay code](../../scripts/analyze_kam_llama_acquisition.py)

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

### The record-ID diagnostic separates address matching from date selection

Across the four presentation conditions, Llama selected the correct dated record in both the before and after views for **24–31 of 156** addresses. On the original hashed-label chronological presentation, it chose the right address in all 156 before views and selected a stale publication in **128**. A stale selection still copied the correct numeric value in **37**. In the after views the same reader selected the exact dated record in **129**. High address accuracy alongside low before-view date accuracy motivates scoring exact record identity alongside copied value. These are development diagnostics with a constrained output contract. The no-record variant has only the null label available. [Record scores](../../results/general_benchmarks_evidence_loss/ld-revision-record-labels-dev-summary.json) · [Field-level error audit](../../results/general_benchmarks_evidence_loss/ld-revision-record-labels-dev-errors.json)

## LD12-E007 · Fit equal-budget memories on disjoint earlier releases

Fit on **254** addresses observed in 2021–2022 across 14 countries. Calibrate on **67** addresses observed in 2024 across seven different countries. Restrict the fit publications to 2021–2023 and calibration publications to 2024–2025. These partitions share no observation month, country, publication dates or raw episode record. Each case retains 12 distractors from other addresses in the same partition. One eligible calibration case lacks the required 12 distinct distractors. Keep the independent Fed pool out of feature learning, fitting, calibration and decisions about hyperparameters.

Compute isolated frozen Llama features for the query and each unique record description once. Exclude numeric payloads from text encoding. Use the same seeded 256-coordinate projection, the same trainable 48-coordinate query and key maps, the same typed relation head and the same null key. The radial reader uses the dot row with the key-energy correction. The common query-energy term cancels within the normalized row. Match initialization, record exposure, parameters and the 650 sampled training steps across seeds 721311, 721321 and 721397. A learned key is installed only when the known arrival and publication both permit it. Score the full candidate row in each arm. The typed latest-publication scan is an exact reference. The question-only and full-history Llama controls supply different visibility conditions. These fits isolate record-level routing with a common event store and freeze the Llama weights.

Require agreement between installed-only replay and masked dense scoring, and exact equality after replacing masked future features. Verify the explicit radial and key-energy calculations numerically. Report before/after joint exact record recovery, sham retention, an artificial unknown address with correctly typed records removed, and a presentation reversal. Use paired calibration discordance and block sensitivity before setting independent transfer size and locking the checkpoint. Further claims about end-to-end update cost require a separate timing experiment on the same event streams. [Frozen split and source pins](../../results/general_benchmarks_evidence_loss/ld-revision-training-split-manifest.json) · [Frozen encoder plan](../../results/general_benchmarks_evidence_loss/ld-revision-encoder-manifest.json) · [Matched fit and replay checks](../../scripts/fit_kam_revision_memory_heads.py) · [Lean norm decomposition](AttentionGeometry.lean)

## LD12-E008 · Time the same learned reads after a single archive write

On all 67 calibration addresses and the three checkpoint pairs from LD12-E007, replay the authenticated before-to-after record addition and issue **one, four or sixteen** reads after the write. Compare raw feature storage with repeated projection, projected key caching, and projected key plus key-energy caching for radial. Randomize order within the same case and worker across five repetitions. Verify selected record identity and logits against the masked full row. Report p50, p95 and the paired median relative timing change with case-bootstrap intervals. Require a paired median saving of at least **10%** at four reads with lower intervals above zero across all three seeds to claim a practical profiled gain. The timer covers an in-memory write and record-ID selection using cached Llama features. Frozen encoder, retrieval from disk, and generation are separate costs. [Paired write and read profiler](../../scripts/benchmark_kam_revision_memory_writes.py)

### Both matched heads reach the calibration ceiling

Both heads selected the exact record on all before, after and sham views and abstained on all constructed unknown addresses across all **67 calibration addresses and three paired seeds**. Their mean calibration NLLs were **0.07464** for dot and **0.08216** for radial. The empirical paired resampling interval collapses at zero because every measured pair agrees. That interval describes the observed calibration set. A one-sided independent-address Wilson upper bound for discordance is **3.88%**, corresponding to **122** addresses under the unclustered five-point planning approximation. The actual transfer panel will use all **613** addresses and expose sensitivity to observation-quarter and series blocks. Test the fixed 650-update checkpoints and keep the two-point sham guardrail and five-point advancement criterion. The 52 observation quarters provide a distinct time-block axis. [Calibration and planning receipt](../../results/general_benchmarks_evidence_loss/ld-revision-memory-calibration-summary.json) · [CPU job records](../../results/general_benchmarks_evidence_loss/ld-revision-memory-fit-scheduling.txt)

The shared frozen encoder processed **3,804** unique query and record descriptions and **96,063** tokens in **29.50 seconds** after loading on an L4. The downstream paired heads took about two seconds each per seed on HPG CPUs. The reported encoder time is a batched feature-build measurement. [Frozen encoder receipt](../../results/general_benchmarks_evidence_loss/ld-revision-encoder-receipt.json) · [L4 allocation](../../results/general_benchmarks_evidence_loss/ld-revision-encoder-scheduling.txt) · [Record-ID L4 allocation](../../results/general_benchmarks_evidence_loss/ld-revision-record-labels-dev-scheduling.txt)

## LD12-E009 · Open predictions on the independent quarterly archive

Lock all 613 candidate addresses as the transfer test, with all six 650-update checkpoints fixed by hash. Read one addressed value at the same nominal quarter cutoff across before, after and sham. Draw 12 distractors from distinct addresses in the pinned archive and permute the full visible candidate row by a fixed hash. Map the source's quarter coordinates to quarter-end ordinals for the encoder and paired time features. Publication is known only at the archive's quarter granularity. The before view adds one simulated quarter of local arrival delay, and the after view makes the target revision available. Use the full canonical cohort as primary. Repeat with synchronized alias renaming and an equal 1,461-day shift in both cutoff and record clocks, alongside a 48-month observation shift. These controlled substitutions preserve typed relations and visible rows bit for bit while changing the frozen encoder text. They test invariance to consistent recoding.

Compute paired joint exact dated-record recovery and sham retention conditional on the three fitted seed pairs. The advancement criterion requires radial recovery at least **five points** above dot, a paired lower interval above zero, and a sham retention lower bound within **two points** of dot. Report copied numeric value, unknown-address abstention and observation-quarter, series and crossed resampling separately. Use independent scoring against the sealed numeric oracle after saving predictions. The model runner receives the input archive dates and two-clock visibility bits and receives neither numeric payloads nor oracle results. [Locked test inputs and fit hashes](../../results/general_benchmarks_evidence_loss/ld-revision-fed-transfer-manifest.json) · [Independent encoder and inference runner](../../scripts/eval_kam_revision_memory_fed_transfer.py)

### Caching projected keys reduces the profiled write and read cost

All replay paths selected the same dated record and stayed within the logit tolerance. Across the three seeds and four reads per new write, caching projected keys saved a paired median **24.5–24.6%** for dot and **21.7–22.1%** for radial. The smallest lower bounds were **24.2%** and **21.4%**. Both passed the practical gate. The folded radial implementation saved **38.9–39.3%** versus repeated projection, with a **484–538 µs** p50. Its read path also omits the redundant all-true mask after the event store admits the visible records. [Exact parity and timing](../../results/general_benchmarks_evidence_loss/ld-revision-memory-write-summary.json) · [CPU allocations](../../results/general_benchmarks_evidence_loss/ld-revision-memory-write-scheduling.txt)

Under the same unmasked scorer, caching radial key energies saved a further **9.2–9.8%** over caching projected keys alone at four reads. The minimum paired lower bound was **8.8%**. Combined caching saved **31.4–31.8%** against repeated projection and yielded a **479–532 µs** p50. All 67 cases retained exact selected-record parity across the three seeds. This isolates the incremental norm saving on AMD EPYC 7702 under the in-memory replay contract. [Unmasked score and latency receipt](../../results/general_benchmarks_evidence_loss/ld-revision-memory-write-unmasked-summary.json) · [HPG CPU allocations](../../results/general_benchmarks_evidence_loss/ld-revision-memory-write-unmasked-scheduling.txt)

### Independent transfer gains vary sharply across fit seeds

| Canonical Fed outcome | Dot | Radial | Radial minus dot |
|---|---:|---:|---:|
| Joint exact dated record | 60.90% | 75.37% | **+14.46 pp** |
| Joint exact copied value | 60.90% | 75.37% | +14.46 pp |
| After-update exact record | 100.00% | 100.00% | 0.00 pp |
| Sham exact record | 60.90% | 75.37% | +14.46 pp |
| Unknown-address abstention | 100.00% | 99.18% | −0.82 pp |

The canonical joint result cleared the prespecified average advancement gate. Its crossed series-and-quarter 95% interval was **+9.51 to +19.36 pp**, conditional on the three fitted pairs. The per-seed changes were **+61.50, −7.99 and −10.11 pp**. Among correct before views, both heads retained every correct choice after a sham change. The before-view result therefore drives the joint and sham differences. Exact copied values and exact dated records agree at the paired endpoint for both arms.

With exactly the same typed relations and visibility bits, renaming the series changed both heads' absolute pair recovery substantially. Dot fell to **26.32%** and radial to **60.69%**. The equal clock shift changed the scores to **65.91%** and **79.93%**, respectively. The recoding stresses are paired interventions on the frozen input representation. They show material reliance on encoded series names and dates even with explicit typed features. The L4 encoded 6,659 unique descriptions in **64.50 seconds** after loading. [Paired transfer outcomes and block intervals](../../results/general_benchmarks_evidence_loss/ld-revision-fed-transfer-summary.json) · [HPG GPU allocation](../../results/general_benchmarks_evidence_loss/ld-revision-fed-transfer-scheduling.txt)

## LD12-E010 · Compare full-history reading on the identical archive views

Show the same visible records and their numeric payloads to untouched Llama. Compare fixed chronological and permuted tables. Reverse the record ID assignments independently of the table ordering. For each of the 613 addresses, test before, after, sham and unknown using the same question and nominal cutoff. Score exact selection, copied value and the distinction between a stale correctly addressed record and a wrong address. Keep the numeric oracle and record-ID mapping outside the GPU stage. The full-history result uses constrained IDs and supplies an evidence-complete comparison for this interface. [Chronological manifest](../../results/general_benchmarks_evidence_loss/ld-revision-fed-history-chronological-manifest.json) · [Permuted manifest](../../results/general_benchmarks_evidence_loss/ld-revision-fed-history-permuted-manifest.json) · [Reader and scorer](../../scripts/eval_kam_revision_fed_history.py)

### Table order affects full-history recovery

| Full-history Llama presentation | Joint dated record | Joint copied value | Unknown abstention |
|---|---:|---:|---:|
| Chronological, hashed labels | 291 / 613 | 308 / 613 | 112 / 613 |
| Chronological, reversed labels | 310 / 613 | 326 / 613 | 104 / 613 |
| Permuted, hashed labels | 230 / 613 | 238 / 613 | 96 / 613 |
| Permuted, reversed labels | 222 / 613 | 233 / 613 | 93 / 613 |

Chronological order improved the exact paired score under both label assignments. On before views, Llama selected the wrong address in **131–132** chronological presentations and **264–270** permuted presentations, out of 613 for each assignment. In the after view, the chronological condition had **118–124** stale selections at the right address, compared with **58–60** under permutation. Full-history Llama saw the same visible rows as the fitted heads and handled address equality and chronology from the table text. The fitted heads received parsed equality and age features. The comparison measures the two complete interfaces. [Paired-view counts and error categories](../../results/general_benchmarks_evidence_loss/ld-revision-fed-history-summary.json) · [Two L4 allocations](../../results/general_benchmarks_evidence_loss/ld-revision-fed-history-scheduling.txt)

## LD12-E011 · Locate the transfer errors in the abstention decision

Re-encode the locked holdout and reproduce every original decision across both fit families, all three seeds and all three renderings. For diagnostics on this opened panel, score affinity, learned typed relations, and key energy separately, and impose an exact typed-address filter. A second control selects the newest visible record by publication. The same control also uses only the clipped age coordinate seen by both fitted heads. The rank has no top-age ties anywhere in this panel.

All **719 dot** and **453 radial** canonical before-view errors across the three seeds chose the null prototype. The typed-address constraint restored **613 of 613** joint pairs and all unknown abstentions in every fit and rendering. The learned typed-score term alone also restored every known pair and falsely accepted every unknown. Exact address followed by publication or clipped age recovered all four views for every case. These post-hoc controls distinguish evidence sufficiency from chronology once the correct typed address is available.

Turning off the radial key penalty at inference restored all **613** joint pairs in each radial-trained checkpoint in all three renderings and caused it to falsely accept every unknown. Adding the same penalty to dot-trained weights dropped joint pair recovery to zero on the canonical panel. The penalty's effect depends on the fitted representation and its scale relative to the null prototype. For clean typed archive queries, retain deterministic address and publication resolution. The learned test should now center on whether unreliable or ambiguous text supplies the right structured address and appropriate abstention. [Exact replay and component scores](../../results/general_benchmarks_evidence_loss/ld-revision-fed-component-diagnostic.json) · [GPU accounting](../../results/general_benchmarks_evidence_loss/ld-revision-fed-component-scheduling.txt)

## LD12-E012 · Compare prequential readouts with a verified least-squares control

Use fresh eight-state Markov episodes with an initially hidden regime switch or no switch. Give every estimator the same visible source state and observe the next symbol after prediction. Compare dense recursive least squares with its diagonal update, a constant-step squared-loss gradient update, and prior-centered discounted ridge. Unit one-hot features make constant-step gradient descent and normalized LMS the same update. Select only the step and discount on a disjoint 512-episode development panel. Lock separate 1,024-episode test panels at matched and shifted concentrations and switch ranges. Use expected NLL in the 16 transitions beginning at the switch, sampled NLL, and late expected NLL on retained episodes. Require an improvement of 0.01 nats with paired evidence and a retained-loss upper bound at most 0.01 nats.

In one row, prior-centered ridge has an exact squared-deviation gap around its unique minimum at positive regularized mass. Inserting a unit-weight observation updates that minimum by one over the new mass times the prediction residual. Setting prior mass and mean to the equivalent pseudo-counts produces the stationary posterior predictive. The proof covers exact arithmetic for this one-hot control. Benchmarks separately check floating-point parity and unchanged predictions after future-token perturbations. [Lean source](PrequentialRidge.lean) · [Prequential runner](../../scripts/kam_markov_prequential_readouts.py)

### Diagonal least squares preserves probabilities and fixed forgetting misses retention

On both 1,024-episode panels, all suffix counterfactuals passed. Dense and diagonal RLS agreed with the stationary count predictor to **6.7 × 10⁻¹⁶** or better. Diagonal RLS used **576 versus 1,024 bytes** of persistent FP64 state per episode and reduced median batched CPU replay time from **79.6–80.8 ms** to **34.2–34.9 ms**. The profiled interval includes output allocation and updates. Discounted ridge matched the independent discounted count implementation exactly.

The selected constant step of **0.06** and discount of **0.97** improved the early post-switch NLL by **0.179** and **0.220 nats** on the matched panel, and by **0.113** and **0.368 nats** on the shifted panel. Both missed the retained-episode guardrail. Late retained NLL worsened by **0.027–0.060 nats** for constant step and **0.116–0.212 nats** for discounted ridge. On the shifted panel both also increased overall expected NLL. The next matched adaptation comparison should isolate change detection and conditional state reset, using these compact stationary and fixed-forgetting controls. [Frozen cohorts and development selection](../../results/general_benchmarks_evidence_loss/ld-prequential-readouts-manifest.json) · [Risk intervals and replay times](../../results/general_benchmarks_evidence_loss/ld-prequential-readouts-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-prequential-readouts-scheduling.txt)

## Next comparisons after the revision and acquisition audits

1. **Uncertain archive addresses.** Freeze naturally used series aliases and authored relative cutoff phrases, with independent fit, calibration and test series and time blocks. Reserve ambiguous aliases whose candidate interpretations have agreement and disagreement on the requested value. Compare lexical, frozen embedding and learned address resolution ahead of the same exact two-clock executor. Measure entity, observation and cutoff resolution separately from value accuracy and unknown rejection. A new source audit found **341** eligible addresses across ten unseen series and 40 observation quarters from **2002–2011**. Direct and SQL replay agreed on all **1,023** before, after and sham views. This reserves archive inputs and their oracle ahead of query construction and fitting. [Official vintage catalog](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history) · [Sealed archive cohort](../../results/general_benchmarks_evidence_loss/ld-fed-query-resolution-candidate-manifest.json) · [Verified clock consensus](ClockRouting.lean)
2. **Skill acquisition at matched exposure.** Train the shared shallow decoder, widened feed-forward control and fixed- and learned-bank variants on a single task mixture with equivalent supervised target counts. Give each skill an independent holdout and a deterministic or posterior reference. Start with transition prediction, delayed copy, key–value recall and a composition task with unseen combinations. Freeze onset thresholds per skill, retain censored runs and compare integrated performance by updates, tokens and measured training time. Record routing use, effective rank and gate gradients on the same checkpoints, then intervene on a fixed subspace only where a measured difference warrants it. [Existing matched training and checkpoint runner](../../scripts/kam_learning_dynamics_markov.py)
3. **Adaptive reset.** Use independently generated repeated or gradual regime shifts to compare prior-centered ridge, the fitted fixed-forgetting controls and a change detector driving conditional resets. Match updates and available observations. Measure recovery and retention before expanding the estimator or model scale. Keep the earlier single-change Bayesian mixture as a separate reference with its stated prior. [Matched prequential controls](#ld12-e012--compare-prequential-readouts-with-a-verified-least-squares-control)

## LD12-E013 · Resolve open archive mentions before exact execution

Use the known measure span, observation phrase and cutoff phrase as distinct user input fields. Keep three disjoint sets of publisher series and dates. Fit on seven series with **139** underlying 2014–2018 addresses, calibrate on five with **98** 2020–2024 addresses, and test on ten new series with **341** 2002–2011 addresses. The learned step sees one feature per distinct phrase. Use publisher titles as the candidate descriptions and authored meaning-preserving aliases, unresolved aliases and unknowns as queries. The archive uses actual vintage values and one controlled arrival intervention per paired episode.

Compare exact titles and codes, token and character similarity, frozen Llama cosine, and independently scaled dot and radial scores. The learned scores start at approximately the same normalized geometry and use **513** parameters and three paired seeds. Select each knownness floor on distinct calibration unknown phrases, then independently select the series membership band from uniquely resolved and ambiguous phrases. The same deterministic executor parses the supplied date fields, selects the latest visible publication for each permitted interpretation, and emits only on agreement of exact dated record. The primary endpoint is paired exact dated-record recovery over the before and after views for known aliases. Report unknown false acceptance, interpretation-set accuracy and recoverable ambiguity separately. Resample by series and by distinct alias wording. [Frozen manifests](../../results/general_benchmarks_evidence_loss/ld-fed-query-resolution-request-manifest.json) · [Alias and source registry](REVISION_QUERY_REGISTRY.json) · [Fitness and calibration runner](../../scripts/run_kam_fed_query_resolution.py)

### Maximum similarity fails as a knownness score

All calibrated matchers rejected every one of the **341** supported aliases on the held-out episodes. The exact-name shortcut resolved all **341** publisher titles and codes, illustrating the executor's performance once the series is known. The lexical, cosine, matched dot and matched radial alias endpoints all stayed at zero. Their collapsed paired intervals reflect identical outcomes on this panel.

The 341 cases used **30** distinct alias forms and ten near-matching unknown forms. Before applying the gate, lexical ranking placed **29 of 30** known aliases first, frozen cosine placed **9**, scaled dot **12**, and scaled radial **10–11** across the three seeds. Maximum similarity separated known from unknown wording poorly, with AUROC from **0.16 to 0.24** across the matched and reference arms. Unknown phrases tended to score more highly because each named a closely related but distinct quantity. Calibration used eight distinct unknowns, so the 10% acceptance cap allowed zero such phrases. Preserve these locked results. Follow up with direct catalog reading, then test semantic equivalence against shortlisted candidates on a fresh confirmatory set. [Frozen paired scores](../../results/general_benchmarks_evidence_loss/ld-fed-query-resolution-summary.json) · [Ranking and gate diagnostic](../../results/general_benchmarks_evidence_loss/ld-fed-query-resolution-rank-diagnostic.json) · [HPG embedding receipt](../../results/general_benchmarks_evidence_loss/ld-fed-query-resolution-encoding.json)

The executor's Lean specification returns a dated record exactly when the interpretation list is nonempty and every choice resolves to that same record. A missing or conflicting interpretation forces abstention. A genuinely supported clarification preserves an existing answer. Reordering or duplicating choices never changes the decision. The statements apply to the supplied interpretation set. Correct language resolution is measured separately. The test fixture verified **6,615** views against SQLite before fitting. [Exact interpretation agreement](ArchiveInterpretations.lean)

### Direct catalog reading as a diagnostic

The matched embedding outcome motivates a direct catalog reader with the same frozen Llama. The model sees the measure phrase and the full catalog of publisher titles at once. It must select the matching title, no match, or more than one plausible match. Use three pinned title orders with corresponding numeric labels across 213 presentations. Catalog prompts contain no archive values or availability clues. This comparison was selected after the embedding outcomes were opened. Treat it as diagnostic and require a fresh release cohort for a confirmation claim. [Frozen prompt manifest](../../results/general_benchmarks_evidence_loss/ld-fed-catalog-reader-manifest.json) · [HPG reader](../../scripts/eval_kam_fed_catalog_reader.py)

The joint reader recovered **30 of 30** distinct supported aliases and **341 of 341** corresponding archive pairs in every title order. It selected the correct unknown label for **zero of ten** unknown forms and the correct ambiguity label for **zero of four** collision forms. One title order returned the ambiguity label for one unknown form. This would abstain on 35 requests but misstates their category. The capability to rank the exact measure is present in the joint reader. The reliability problem is deciding whether any listed measure is entailed. [Three-order outcomes](../../results/general_benchmarks_evidence_loss/ld-fed-catalog-reader-summary.json) · [HPG run records](../../results/general_benchmarks_evidence_loss/ld-fed-query-resolution-scheduling.txt)

## LD12-E014 · Verify shortlist candidates on six new income series

Use the earlier ten-series corpus as calibration. Hold out six new Philadelphia Fed gross domestic income series over **60** archive addresses and **16** observation quarters. The new set separates wages from total compensation, private from total net operating surplus, and pretax from after-tax adjusted corporate profits. It includes **24** supported, **12** unknown and **6** ambiguous authored forms. The archive builder checked **180** actual before, after and sham views with an independent SQL scan. [Publisher definitions](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/documentation/gen_doc_GDI.pdf#page=3) · [Frozen archive](../../results/general_benchmarks_evidence_loss/ld-fed-verifier-archive-manifest.json) · [Prompt and calibration manifest](../../results/general_benchmarks_evidence_loss/ld-fed-verifier-request-manifest.json)

Lexical ranking shortlisted the correct title for all **24** supported forms. Apply one frozen Llama binary equivalence judgment per candidate in each numeric label order, then average the signed logit margins. Set a single margin floor on calibration, with caps of 10% for any proposal on unknowns and 25% for accepting a unique series on ambiguous requests. A request resolves when exactly one candidate clears that floor.

| Method | Supported forms correct | Unknown forms accepted | Ambiguous forms accepted as unique |
|---|---:|---:|---:|
| Direct catalog, ascending | 23 / 24 | 12 / 12 | 6 / 6 |
| Direct catalog, descending | 19 / 24 | 12 / 12 | 5 / 6 |
| Direct catalog, shuffled | 21 / 24 | 11 / 12 | 6 / 6 |
| Lexical shortlist and calibrated verifier | 5 / 24 | 0 / 12 | 0 / 6 |

The verifier resolved **20 of 30** supported calibration forms and **five of 24** fresh forms. Its test decisions recover **35 of 240** known-alias archive pairs after exact execution, counting four forms per dated address. Its false-acceptance counts on the twelve unknown and six ambiguous forms describe this small cohort. Preserving high supported-alias recall while rejecting closely related quantities remains open. The verification stage processed **34,236** tokens in **10.61** batched forward seconds. Three-order catalog reading processed **42,954** in **13.61** seconds on the same L4. These figures use different presentation counts and measure the forward stage. [Per-method results](../../results/general_benchmarks_evidence_loss/ld-fed-verifier-summary.json) · [L4 job](../../results/general_benchmarks_evidence_loss/ld-fed-verifier-scheduling.txt)

## LD12-E015 · Reset prior counts only after prefix evidence of change

At each observed transition, compare the new label's probabilities under a recent window and the current long-running count state. Accumulate the penalized log likelihood ratio with a zero floor. A threshold crossing reinitializes the long-running counts from the recent window, with an eight-transition cooldown. Make each prediction before processing its label. Select window and threshold on 512 development episodes with one abrupt change. Freeze the **12-transition window** and **8.0 threshold** before opening the 1,024-episode repeated abrupt and repeated gradual holdouts. Keep the stationary diagonal least-squares, constant-step and discounted baselines fixed from LD12-E012. [Frozen design](../../results/general_benchmarks_evidence_loss/ld-conditional-reset-manifest.json) · [Runner](../../scripts/kam_prequential_conditional_reset.py)

Conditional reset improved early post-change expected NLL by **0.039** nats on repeated abrupt changes and **0.089** on gradual changes. The paired 95% intervals for the reductions were **0.035–0.043** and **0.084–0.094**. Late loss on retained episodes increased by **0.00194 nats** for abrupt changes and stayed level on the gradual panel. It issued at least one false alarm on **three of 270** and **zero of 269** retained episodes. Both cohorts passed the recovery and retention gate. Fixed forgetting adapted faster after changes and continued to exceed the retained-loss allowance. The adaptive implementation took **76.0–77.6 ms** versus **49.3–49.6 ms** for diagonal least squares on the batched CPU replay. [Paired risk intervals and timings](../../results/general_benchmarks_evidence_loss/ld-conditional-reset-summary.json) · [HPG CPU job](../../results/general_benchmarks_evidence_loss/ld-conditional-reset-scheduling.txt)

Only **198 of 1,508** abrupt changes and **174 of 2,265** gradual changes triggered an alarm in the first 16 transitions. The predictive gain averaged over repeated changes is therefore a separate metric from immediate detection. The Lean recurrence proof identifies the statistic exactly as the maximum suffix sum of observed increments since its last reset. It makes no assumption that a detected suffix corresponds to a true distribution change. [Causal threshold statistic](PrequentialCUSUM.lean)

For the **256-step** replay, signed 16-bit event counts and cached row totals reduced count state from **1,024 to 288 bytes** per episode. All probabilities and decisions were bitwise identical to the reference on both 1,024-episode panels. The paired median time saving on the HPG CPU was **0.59%** on abrupt shifts and **1.62%** on gradual shifts. The byte count covers the two count tables and their compact row sums. Timing includes output allocation. [Exact compact replay and timing](../../results/general_benchmarks_evidence_loss/ld-conditional-reset-compact-summary.json) · [CPU allocation](../../results/general_benchmarks_evidence_loss/ld-conditional-reset-compact-scheduling.txt)

## LD01-E003 · Measure acquisition across a balanced capability mixture

Train the original shallow decoder, a widened feed-forward control, and the fixed- and learned-key top-four banks on the same mixture of transition prediction, delayed copy, key–value association and two-table composition. Every row provides exactly one supervised target after a 48-token causal prefix. Each of 4,096 updates uses 16 episodes per skill. The widened and learned-bank arms match stored parameter counts to within 0.5%. The fixed and learned banks share initialization and training examples. Validate exact parsing and change the target using a one-token intervention in each deterministic skill. The Markov task has a prefix-only Dirichlet posterior reference.

Freeze three new paired seeds and independent 512-episode panels at widths 48 and 80. Require an absolute **three-point** association advantage at width 80 over the stored-parameter control, an episode-bootstrap interval above zero and favorable direction in at least two seed pairs. Evaluate all four skills separately at 14 checkpoints, use three successive threshold passes to estimate acquisition, and retain right-censored outcomes. Report expected transition KL, sampled NLL, measured train time, peak memory, and early gate and key gradient trajectories. Keep compute and stored parameter matching as distinct conditions. [HPG runner](../../scripts/kam_mixed_capability_acquisition.py) · [Frozen task mixtures and hashes](../../results/general_benchmarks_evidence_loss/ld-mixed-capability-manifest.json)

### The learned bank misses the association gate

| Condition and skill | Shared decoder | Widened control | Fixed bank | Learned bank |
|---|---:|---:|---:|---:|
| Width 48 key–value recall | 58.59% | 56.77% | 55.08% | 53.06% |
| Width 80 key–value recall | 43.36% | 42.58% | 40.95% | 40.82% |
| Width 48 delayed copy | 98.83% | 99.93% | 100.00% | 99.80% |
| Width 80 delayed copy | 11.33% | 10.16% | 10.55% | 10.55% |

The learned bank's primary difference from the widened feed-forward control was **−1.76 points**, with a paired **−3.91 to +0.39-point** interval. At width 48 it gave **−3.71 points**, with a **−5.40 to −1.95-point** interval. Both intervals condition on the three seed pairs. Two-table composition stayed near the 12.5% chance rate across arms and widths. The delayed-copy failure appeared despite a maximum source distance of **19 tokens**, which fits both widths. All four readers crossed the 80% short-context copy threshold at the **1,536-update** checkpoint across all seeds. No reader reached even 40% sustained at width 80. The trained bank used **69,490** stored parameters and the widened control **69,380**. Learned-bank training steps took **14.6–16.0 seconds** on the same L4 family, compared with **10.1–10.7 seconds** for the widened control. [Matched outcomes and learning curves](../../results/general_benchmarks_evidence_loss/ld-mixed-capability-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-capability-scheduling.txt)

### Delayed-copy alignment on the same inputs

Evaluate all twelve fixed final checkpoints on the identical held-out delayed-copy rows. Reproduce the earlier native predictions at 48 and 80 tokens. At width 80, move all absolute position coordinates back by 32 so the query and correct input token have their training-range phases. At width 48, move the same input up by 32 as a reverse intervention. A separate control keeps the original task marker plus 47 suffix tokens. Assert with the deterministic oracle that every retained case has the same source token and target after shortening. Report exact accuracy, NLL and paired bootstrap intervals. [Position-only runner](../../scripts/audit_kam_mixed_copy_positions.py) · HPG job 53616088.

Holding all 80 input tokens fixed and aligning only their absolute phases lifted the learned bank from **10.55% to 98.57%** exact copy and the widened control from **10.16% to 99.48%**. The paired gains were **88.02** points with interval **85.42–90.56**, and **89.32** points with interval **86.78–91.80**, respectively. The fixed bank and shared decoder also gained **87.04** and **79.95** points. Moving the original 48-token inputs forward by 32 reversed the gains across every architecture. With the task marker retained, the 48-token tail control also reached **99.15–99.93%**. All native predictions matched the original measured rows. The failure depends on absolute phase even when the entire causal history and exact target are held fixed. [Paired position results](../../results/general_benchmarks_evidence_loss/ld-mixed-copy-phase-summary.json) · [L4 accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-copy-phase-scheduling.txt)

## LD02-E002 · Trace and intervene on the four-skill representations

Tap the last query position after attention, after the feed-forward block and after memory in both layers. Replay six locked ages from initialization through 4,096 updates on all four architectures. Measure covariance effective rank, participation ratio, covariance spectrum, linear CKA to the initialized state and the top-eight subspace overlap. Fit fixed-penalty linear probes on the independent validation rows and test on 512 separate rows per skill. The transition probe targets the exact posterior. At the final checkpoint, remove the rank-seven output probe subspace and compare with a random seven-dimensional intervention at the same L2 displacement on every input. Record the paired difference in token loss and the original prediction parity. The recovery run uses the same forward mode and log-softmax as the fit receipts, after the initial audit detected a near-tie mismatch. [Replay and matched subspaces](../../scripts/analyze_kam_mixed_representations.py) · [Pairing and causal summaries](../../scripts/summarize_kam_mixed_representations.py) · HPG job 53616038.

### The output head uses probe-aligned directions for delayed copy

| Skill | Learned bank, probe minus random NLL | Widened decoder, probe minus random NLL | Bank minus decoder paired effect |
|---|---:|---:|---:|
| Delayed copy | +0.5670 | +0.7354 | −0.1684 [−0.1930, −0.1436] |
| Association | +0.3247 | +0.2643 | +0.0604 [+0.0408, +0.0806] |
| Transition | +0.0355 | +0.0346 | +0.0008 [−0.0056, +0.0073] |
| Composition | +0.00003 | +0.00006 | −0.00003 [−0.0020, +0.0019] |

Probe ablation raised delayed-copy loss relative to random ablation in every run of both architectures. The bank's relative reduction in that effect had the same sign in all three seeds. For association, one seed supplied nearly the entire between-model difference. Its positive interval resamples episodes conditional on those fits. Mean L2 displacement was matched per example within each fitted run and averaged **23.60** for the bank and **23.26** for the widened decoder on delayed copy. For association those means were **9.13** and **8.48**. The comparison measures the trained output representation under these interventions. It leaves open whether another application of the bank yields larger or more robust transfer. At the final association layer, effective covariance rank was **14.44** for the learned bank versus **14.32** for the widened control. [Layerwise and causal results](../../results/general_benchmarks_evidence_loss/ld-mixed-representation-summary.json) · [All replay receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-representation-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-representation-scheduling.txt)

### Equal perturbation size preserves the shared copy effect

Use six pinned checkpoints with fresh development and test inputs at width 48 and position-aligned width 80. Fit a separate answer probe on each development panel. At test time set the displacement norm for both architectures to the smaller of their two projection norms for each example. Compare each probe direction with four random subspaces at that exact magnitude. With this stronger control, probe directions still increased loss over random directions in every fit. The bank–decoder difference was **−0.1949** nats at width 48, paired interval **−0.2283 to −0.1609**, and **+0.0494** at aligned width 80, interval **+0.0191 to +0.0793**. Only two of three seed pairs shared the mean sign at each width. This confirms task-relevant directions in both readers and limits any architecture-wide ordering claim. The longer condition required the alignment transformation to retain intact copy accuracy. [Equal-displacement results](../../results/general_benchmarks_evidence_loss/ld-mixed-copy-equal-displacement-summary.json) · [Fresh input and replay code](../../scripts/audit_kam_mixed_copy_equal_displacement.py)

## LD04/LD11-E003 · Compare positional refits on freshly generated longer prompts

Refit the widened control and learned bank with random absolute translations per training batch or with rotary query and key phases. Reuse the pinned original absolute checkpoints because they received the identical example order, labels and update count. Evaluate all three modes on a newly generated 512-episode panel per skill at **48, 80 and 112 tokens**. Require at least **20 points** of improved exact delayed copy at width 80 with a positive paired lower bound, and a paired lower bound of at least **−2 points** at width 48. Measure association, composition and Markov prediction as secondary outcomes. Check logits under a common translation in each fitted rotary model. The exact rotary identity holds for the real-arithmetic Q/K score. Measure finite-precision error independently in the fitted network. [Fresh experiment manifest](../../results/general_benchmarks_evidence_loss/ld-mixed-position-training-manifest.json) · [Matched training](../../scripts/kam_mixed_position_training.py) · [Paired scorer](../../scripts/summarize_kam_mixed_position_training.py) · [Rotation identity](LearningDynamics.lean)

### Rotary transfer is strong in both readers

| Trained position | Reader | Width 48 exact copy | Width 80 exact copy | Width 112 exact copy |
|---|---|---:|---:|---:|
| Absolute | Learned bank | 100.00% | 10.87% | 14.19% |
| Absolute | Widened decoder | 99.87% | 10.29% | 13.15% |
| Translated absolute | Learned bank | 20.77% | 17.06% | 15.89% |
| Translated absolute | Widened decoder | 23.44% | 18.29% | 15.95% |
| Rotary | Learned bank | 100.00% | 98.44% | 73.44% |
| Rotary | Widened decoder | 99.35% | 96.48% | 51.24% |

Rotary training passed both registered 80-token gates. The paired copy gains were **+87.57 points [84.96, 90.04]** for the bank and **+86.20 [83.59, 88.67]** for the decoder. At 112 tokens the bank led the rotary decoder in all three pairs by **8.01–29.69 points**, averaging **22.20 points** higher. This architecture contrast is exploratory. The copy target lies **4–19 tokens** before the final query at every width. At width 112, association accuracy under rotary was **85.48%** for the bank and **87.76%** for the decoder. Composition stayed near one-eighth. The 4,096-step rotary loops took **15.44–15.67 seconds** for the bank and **9.69–11.35 seconds** for the decoder. [Per-task position results](../../results/general_benchmarks_evidence_loss/ld-mixed-position-training-summary.json) · [Raw episode receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-position-training-outcomes.json.gz)

The original jobs saved all six rotary weights before a common-shift assertion failed under the default high matmul setting. Replaying those weights under the same setting found a maximum logit deviation of **0.00118**, zero final predictions changed in the eight-row check per fit, and one top-four support-set change in one layer. With highest matmul precision, maximum deviation was **6.68 × 10⁻⁶**, all original tolerances passed, and no support or final prediction changed in that check. The task outcomes use the original high setting at zero shift. The rotary runs lack the original peak memory observation because the first evaluator exited before logging it. [Same-weight precision replay](../../results/general_benchmarks_evidence_loss/ld-mixed-rotary-precision-summary.json) · [HPG fit and replay receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-position-training-scheduling.txt)

## LD04/LD06-E004 · Confirm the rotary bank comparison and its mechanism

Refit the base decoder, widened decoder, fixed bank and learned bank with the same rotary position rule and 262,144 labels per fit. Use five fresh paired seeds and 1,024 independent test episodes per task at widths 48, 80, 112 and 160. The primary comparison requires the learned bank to lead the widened decoder by **10 points** on width-112 copy, with a positive paired interval and gains in at least four seeds. Directly clamp both fitted K1 memory gates at inference on the same episodes. The causal criterion requires at least a **five-point** native accuracy benefit with the same sign safeguards. Fixed-bank and shared-backbone outcomes separate training-path and learned-key effects. Report post-fit paired-seed as well as paired-episode uncertainty. The protocol holds the relative delay range fixed. [Frozen replication](../../results/general_benchmarks_evidence_loss/ld-mixed-rotary-replication-manifest.json) · [Fit and ablation](../../scripts/kam_mixed_rotary_replication.py) · [Paired analysis](../../scripts/summarize_kam_mixed_rotary_replication.py) · HPG jobs 53632703 and 53632704.

### The exploratory KAM copy lead fails to replicate

| Input width | Learned bank | Widened decoder | Fixed bank | Shared decoder |
|---:|---:|---:|---:|---:|
| 48 | 99.98% | 99.90% | 99.86% | 99.98% |
| 80 | 97.79% | 96.86% | 95.20% | 98.55% |
| 112 | 55.14% | 66.11% | 56.46% | 60.18% |
| 160 | 28.93% | 31.15% | 25.14% | 28.75% |

At width 112, the learned bank averaged **−10.98 points** relative to the widened decoder. The paired interval resampling both fit seeds and episodes was **−37.60 to +11.21**. Two of five seed pairs favored the bank, and the primary gate missed. Holding K1's weights fixed and clamping both bank residuals changed width-112 copy by **−0.020 points** for native minus clamped, interval **−0.273 to +0.195**. The causal improvement gate also missed. This resolves the earlier three-seed lead as seed-sensitive on these fixtures. The training loops ranged **13.44–16.70 seconds** for the learned bank versus **8.56–11.91 seconds** for the widened decoder on L4. [Replicated outcomes and timing](../../results/general_benchmarks_evidence_loss/ld-mixed-rotary-replication-summary.json) · [Twenty episode receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-rotary-replication-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-rotary-replication-scheduling.txt)

## Remaining evidence by work package

| ID | Evidence still needed for the broader claim |
|---|---|
| LD00 | Evaluate a follow-up that preserves top-four membership through training while retaining the measured indexed-read speedup. All 20 product-key and sparse MoE baseline fits have verified on-cluster receipts. Analyze the matched causal-context controls. |
| LD01 | Read the six-skill acquisition results under both equal exposure and the predeclared arithmetic budget. Confirm useful differences under a second learning objective. |
| LD02 | Confirm the measured copy subspace effect at another width or on natural data. Match the intervention size across architectures as well as within each run. |
| LD03 | Collect the fixed-coverage 120k-update trajectories and causal spectral controls. Scope the coverage effect to the tested task and optimizer. |
| LD04 | Establish causal bridge use on disjoint natural development examples to avoid the observed label-slot floor. Measure far-position costs and total efficiency of the tail-preserving rule on a separate held-out panel. |
| LD05 | The generated cue-placement experiment identifies when raw dot, SiLU, and key normalization each suffice. Confirm an inference-visible change that exposes the relevant cue relationship in separately qualified natural inputs. The four-skill factorial and original frozen-encoder head did not show a useful nonlinear improvement. |
| LD06 | Test support count and selection width at matched compute. Confirm functional use on a family where the bank measurably improves the native reader. |
| LD07 | Collect the registered learning-rate replication, clamped-bank evaluations and detached-query ablation. The first factorial opened gradient access while missing causal utility. |
| LD08 | Test whether geometry predicts a useful intervention on a fresh architecture or natural objective. The measured association sensitivity appears in both readers. |
| LD09 | Qualify independent natural evidence ownership and test evolving route or weight drift. Fixed-capacity isolation, protected spans, and the all-read cap distinguish the effects of optimizer state, value movement and read geometry. |
| LD10 | The crossed optimizer test missed its interaction gate. Assess route-conditioned curvature and cross-check update differences with matched causal parameter interventions. |
| LD11 | Collect guided, permuted and uniform results on six tasks under a common rotary schedule. Assess the architecture-by-order interaction and paired probe cost. |
| LD12 | Qualify author-written queries, inference-visible addresses and ambiguity controls on disjoint development input. The six-block signed source passes capacity. Keep the test sealed until the input and class gates pass. |
| LD13 | Keep the verified claim ledger current. Broad advantage needs an independently positive quality-and-cost result on natural tasks. |

The next position check targets natural evidence spans with a fixed-length protocol and predeclared placement contrasts. The optimizer comparison uses rates selected on its independent development grid. The next systems check can profile which remaining device kernels dominate the CUDA graph time. The typed archive executor remains the reference for supplied addresses. Alias tests should improve the knownness decision before spending more compute on radial versus dot reranking.

## LD09/LD11-E004 · Separate curriculum order from the batch collection

Build 1,024 homogeneous 64-example batches per skill in each of four new seed pairs. Expose both architectures to exactly the same 4,096 batches under random order, round-robin, cyclically balanced skill blocks, their reversals, and a replay schedule. In the replay schedule, hold a quarter of each skill's batches and insert them among the next skill's batches. Finish with the final skill's withheld quarter. Assert that the index permutation includes every batch exactly once. The four blocked orders and four reversals put each skill at each phase exactly once. Save optimizer state at the phase boundaries.

Require a **0.02-nat** macro loss improvement for replay relative to blocked order on fresh 48-token test rows, with a paired upper interval below zero and a favorable change in at least three of four seeds. Score final per-skill generalization at width 80. The forgetting comparison uses the three pre-final skills in each blocked schedule and measures development NLL at the end of its phase and again at the end of training. Evaluate learned bank minus widened decoder on this difference, with the same practical threshold and sign requirement. [Locked orders and outcomes contract](../../results/general_benchmarks_evidence_loss/ld-mixed-ordering-manifest.json) · [Training](../../scripts/kam_mixed_ordering.py) · [Paired analysis](../../scripts/summarize_kam_mixed_ordering.py)

### The batch order matters for both architectures

| Change versus blocked training | Learned-bank NLL change | Widened-decoder NLL change |
|---|---:|---:|
| Replay at width 48 | −0.7375 [−0.7684, −0.7061] | −0.6754 [−0.7091, −0.6418] |
| Round-robin at width 48 | −1.1029 [−1.1317, −1.0745] | −1.1651 [−1.1938, −1.1360] |
| Shuffled at width 48 | −1.2299 [−1.2593, −1.2014] | −1.0535 [−1.0831, −1.0230] |
| Replay at width 80 | +0.0988 [+0.0684, +0.1295] | +0.0601 [+0.0273, +0.0928] |

Replay passed within width 48 in both architectures, with improvement in three of four bank seeds and all four widened seeds. Average loss increased at width 80. Under the blocked schedule, old-skill loss increased **1.5167 nats** from its own phase end for the bank and **1.4564** for the widened control. The between-model difference was **+0.0603**, with a paired interval **+0.0314 to +0.0892**. The proposed bank protection missed. The intervals resample held-out episodes conditional on four fitted seed pairs. The corresponding reverse-order difference spanned zero. [Ordering, forgetting and training time](../../results/general_benchmarks_evidence_loss/ld-mixed-ordering-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-ordering-scheduling.txt)

## LD05-E008 · Cross nonlinear projections with score normalization

Insert two learned 48-by-48 affine maps in each bank, initializing them identically to the identity. Apply either an identity activation or twice SiLU independently after the query map and the key map. Cross these four activation settings with unnormalized dot, normalized dot scaled by square root of dimension, and raw negative squared distance divided by two. Unit dot and half squared distance differ by a constant in exact arithmetic. Use one fitted normalized kernel for that equivalence. Train a separate widened decoder at the same stored-parameter budget. All cells use 4,096 updates, the same labels per seed, three fresh seeds, and 512 independent test examples per skill and width.

The primary comparison is both nonlinear maps versus both affine maps under normalized dot at width 48. Require a **three-point** association improvement, a positive lower paired bound and positive direction in at least two seeds. As post-fit interventions, change only the routing temperature to one half or twice its training value, and replace each trained SiLU with the tangent at its development mean preactivation. For a nonzero normalized vector, compute the directional derivative by removing its component along the unit vector and dividing by the original norm. Verify the implemented Jacobian against automatic differentiation in a CPU fixture. Report the Jacobian spectra before and after fitting. [Locked design](../../results/general_benchmarks_evidence_loss/ld-mixed-query-geometry-manifest.json) · [Run and derivatives](../../scripts/kam_mixed_query_geometry.py) · [Tangent projection properties](NormalizedQueryTangent.lean)

The registered both-SiLU normalized-dot difference was **−0.33 points [−1.69, +1.11]**, with one of three seeds positive. Association reached **49.28%** for both SiLU and **49.61%** for both affine at width 48. The unnormalized-dot both-SiLU change was **−4.04 points** and the raw radial change was **+0.26 points**, both secondary comparisons. Under normalized dot, the final mean query-Jacobian effective rank was **20.50** with both SiLU and **37.01** with both affine. Replacing SiLU with the development tangent changed the native association NLL by at most **0.000062** nats across the three normalized nonlinear fits. Halving or doubling the frozen routing scale changed it by at most **0.000049** nats. Changed geometry alone produced little causal movement on these held-out outcomes. [All contrasts and derivatives](../../results/general_benchmarks_evidence_loss/ld-mixed-query-geometry-summary.json) · [Fit receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-query-geometry-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-query-geometry-scheduling.txt)

## LD00-E002 · Match estimated arithmetic separately from token exposure

Count matrix multiply-adds for QKV and output projections, causal score/value products, the three feed-forward projections, vocabulary projection, all-support bank scoring, and top-four value contraction. Use two FLOPs per multiply-add and the corresponding forward plus two backward contractions. Under triangular causal pair counting, the learned bank uses **1.232 billion** estimated FLOPs per step and the widened decoder **1.279 billion**. Matching the bank's 4,096 updates takes **3,943** updates of the widened decoder. Replay exactly the first 3,943 original batches in a new widened fit and evaluate both full checkpoints and the arithmetic-matched control on fresh rows. Also report full-pair sensitivity and measured L4 time. The arithmetic model excludes optimizer, normalization, activation, weight movement, and routing comparison and gather work. [Arithmetic ledger and heldout hash](../../results/general_benchmarks_evidence_loss/ld-mixed-arithmetic-manifest.json) · [Matched fitting and replay](../../scripts/kam_mixed_arithmetic_match.py)

The 4,096-step bank recovered **38.54%** of fresh width-80 associations. The widened decoder recovered **37.70%** at 3,943 arithmetic-matched updates and **41.47%** at equal label exposure. The respective bank-minus-decoder gaps were **+0.85 points [−1.37, +3.06]** and **−2.93 [−4.88, −0.91]**. The matched update budgets were within **0.001%** under the triangular estimate and within **0.24%** under the full-pair sensitivity. The widened optimizer loop took **9.05–9.34 seconds** at the arithmetic-matched budget, versus **14.58–16.01 seconds** from the published L4 bank training receipts. The arithmetic estimate is a separate resource axis from measured time. [Fresh matched scores and budgets](../../results/general_benchmarks_evidence_loss/ld-mixed-arithmetic-summary.json) · [HPG receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-arithmetic-scheduling.txt)

## LD06-E009 · Separate support specialization from causal utility

Replay both fixed- and learned-bank checkpoints at initialization, step 1,024 and step 4,096. Record the exact top-four assignments and routing weight mass at the last query token on a fresh development panel. Track zero-visit supports, effective support counts, routing entropy, the fourth-versus-fifth margin and weight movement. At each final fit, delete the four development-most-used supports per layer for each skill and compare with four equally sized random support deletions. Also disable the whole bank by setting the residual gates to zero. Measure all interventions on a separate 512-episode test panel per skill.

In the second layer, mean between-skill routing-weight Jensen–Shannon divergence grew from **0.1220 to 0.3862 nats** for the learned bank and from **0.1220 to 0.3244** for the fixed bank. Learned key movement averaged **0.42–0.63** in L2 across layers and seeds. Fixed keys had zero motion. On held-out association, deleting frequently assigned supports increased learned-bank loss by **0.00064 nats** versus random deletion, paired interval **−0.00034 to +0.00161**. Disabling the bank changed it by **+0.00041 [−0.00006, +0.00087]**. Task-dependent routing and key movement appeared even though these causal effects were small. [Routing and interventions](../../results/general_benchmarks_evidence_loss/ld-mixed-support-use-summary.json) · [Replay code](../../scripts/audit_kam_mixed_support_use.py)

## LD07-E003 · Test route warm-up and bank-specific learning rate

Cross a constant top-four bank with a staged route width of 32, 16, eight and four at updates 0, 384, 768 and 1,024. Independently compare the base learning rate with a threefold multiplier for bank values and keys. Keep the backbone and gate learning rates fixed. Use the same batch order, initialization and supervised exposure in every cell. Test every fit at top four and measure loss again with both bank gates disabled. Require a **0.005-nat** increase in the association NLL effect of disabling the annealed bank, a positive lower paired bound and positive direction in at least two seeds, while retaining native accuracy within the one-point noninferiority margin. Record key and value gradient support and the extra training cost. [Frozen design](../../results/general_benchmarks_evidence_loss/ld-mixed-sparse-warmup-manifest.json) · [Implementation](../../scripts/kam_mixed_sparse_warmup.py)

At update two, annealing gave all **32** support rows gradients in both layers and all seeds. Top-four routing reached **24–29** key rows in the second layer. On width-48 association, annealing at base LR improved exact accuracy by **1.56 points [0.20, 2.93]** while the incremental NLL cost of disabling the bank was **−0.00046 [−0.00193, +0.00094]**, missing the causal utility criterion. The exploratory annealed 3× arm reached **94.08%**, compared with **88.997%** for static base LR. Its native-to-disabled loss change was **+0.00027** nats. Route and LR changes may affect how the backbone learns during training even when the fitted bank contributes little at inference. Matched L4 loops took **15.76–16.59 seconds** for the base-LR annealing and **14.73–14.84** for static base LR. [Four-cell results and gradient coverage](../../results/general_benchmarks_evidence_loss/ld-mixed-sparse-warmup-summary.json) · [Episode and timing receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-sparse-warmup-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-sparse-warmup-scheduling.txt)

## LD10-E002 · Compare optimizers at the same tuning effort

Use the same rotary backbone, architecture pairing, minibatches and 4,096 updates in every cell. Compare AdamW with rectified Adam, using decoupled weight decay of 0.01, first and second moment coefficients 0.9 and 0.999, and identical treatment of matrix, vector and scalar parameters. Measure practical training time for the native fused AdamW and native foreach RAdam paths separately from the matched update and exposure comparison. Run three learning rates in each cell and select one using macro development NLL across four tasks, three widths and three independent tuning seeds. Lock those choices before the final five new paired seeds can evaluate the test panel. The primary is an architecture-by-optimizer interaction in test NLL with a practical margin of **0.03 nats** and favorable direction in at least four seeds. Trace weight, gradient and realized update norms of the attention, FFN, key/value, gate and remaining groups. [Locked optimizer study](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-manifest.json) · [Matched fit and selection](../../scripts/kam_mixed_optimizer.py)

Development selected learning rates **0.001 for AdamW** and **0.003 for RAdam** in both architectures. Each choice is the independent minimum over the three locked candidate rates, averaged over the registered development tasks and three tuning seeds. All 12 original tuning receipts are archived. The test runs use those fixed rates. [Frozen rate decision](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-selection.json) · [Tuning receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-tuning-outcomes.json.gz)

All **20** held-out fits completed on NVIDIA L4. The interaction `(RAdam − AdamW) for KAM minus the same difference for the widened decoder` was **−0.1250 nats**. The 95% paired interval conditional on the five fitted seeds was **[−0.1436, −0.1069]**. Resampling fit seeds and episodes gave **[−0.3107, +0.0331]**, and **three of five** seeds favored the proposed interaction. The crossed interval and the seed criterion missed. Both readers had higher macro accuracy under RAdam, and the widened reader also had higher macro NLL. [Held-out interaction and losses](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-summary.json) · [All 20 test receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-test-outcomes.json.gz) · [Tuning and test schedule](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-scheduling.txt)

| Reader | AdamW NLL / accuracy | RAdam NLL / accuracy | AdamW / RAdam median training time |
|---|---:|---:|---:|
| Learned bank | 1.34938 / 48.34% | 1.32019 / 51.62% | 15.49 / 16.03 s |
| Widened decoder | 1.43140 / 46.84% | 1.52723 / 48.02% | 11.15 / 11.75 s |

Training time compares the tested fused AdamW and foreach RAdam implementations. A descriptive breakdown attributes **85.6%** of the observed interaction to 80- and 112-token delayed-copy rows. At width 112, RAdam raised copy NLL by **0.576** for KAM and **1.412** for the widened decoder. In the widened reader, altered correctness accounted for **1.035 nats**, and episodes both optimizers got wrong contributed **0.360 nats**. The apparent association gains largely came from one seed. Parameter-group ratios describe distinct fitted trajectories and give no isolated module effect. [Width, skill, correctness and update-norm breakdown](../../results/general_benchmarks_evidence_loss/ld-mixed-optimizer-behavior.json) · [Recomputation](../../scripts/analyze_kam_optimizer_behavior.py)

## Causal radius separates longer inputs from longer retrieval delays

For a fixed causal window, each layer reads an interval that ends at its query. The dependency radius of a stack is bounded by the sum of the individual radii. A tokenwise fixed bank contributes zero radius. If two prompts agree throughout the resulting final interval and have different correct labels, any deterministic reader with that radius must fail on at least one. The bank can still transform the information present inside that interval. The proof separates the role of a fixed dictionary from a memory stream that has its own state. Our rotary width test uses full causal attention and query delays of 4–19 at every width. Its result measures transfer to longer input contexts at those delays. [Five Lean theorems](LocalCausalRadius.lean)

## LD08-E002 · Compare exact predictive sensitivity across skills and layers

Tap the last query position after the decoder block and before the memory residual. At both layers and steps 0, 1,024 and 4,096, differentiate all eight output logits and fit the Fisher, uncentered AGOP, centered AGOP and activation covariance on 128 development episodes per skill. Apply fixed-norm **0.25** signed displacements along the top or bottom Fisher, top covariance, top centered-AGOP or a random rank-four basis on 256 independent held-out episodes. Use the same displacement norm in both fits. Covariance measures where activations vary, predictive Fisher weights local logit directions according to the model's own categorical probabilities, and gold-label NLL measures the effect on task performance.

The final first-block association Fisher directions caused **8.66× [5.20, 17.10]** the predictive KL of random directions for the learned bank and **11.34× [4.75, 17.51]** for the widened control. Both passed the primary sensitivity threshold using crossed fit-seed and episode resampling. Those large ratios correspond to Fisher perturbation KL of **0.000564** and **0.001150** nats, respectively. The Fisher-minus-random gold NLL changes were **+0.000429** and **+0.000897** nats. On delayed copy, covariance directions were at least as sensitive as Fisher directions at the final first block, even though Fisher exceeded the random direction effect. The association comparison supports a shared local sensitivity result.

The common-gradient shift preserved centered AGOP and Fisher in every calculation. Two randomized subspace iterations had at least **99.55%** leading-subspace overlap with the exact predictive Fisher eigenspace across the tested cells. Symmetric finite differences under a separate **0.001**-norm check had maximum absolute logit error **1.21 × 10⁻⁶** and maximum relative L2 error below **0.30%** on the sampled directions and points. The sketch approximates the already formed 48-dimensional operator. [Pinned model and panel specification](../../results/general_benchmarks_evidence_loss/ld-mixed-fisher-manifest.json) · [Paired results](../../results/general_benchmarks_evidence_loss/ld-mixed-fisher-summary.json) · [Raw receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-fisher-outcomes.json.gz) · [Intervention code](../../scripts/audit_kam_mixed_fisher.py)

## LD04/LD06-E005 · Move the necessary value outside the trained delay range

Use the separately fitted rotary checkpoints. Build a block of twelve unique key–value pairs and query one key. Keep the assignments, question, and background tokens fixed while putting the block near, at the middle, or far from the query. For each placement, form a second prompt by changing only the queried key's value, with the replacement always different. Both prompts must select their own correct answer to count as a success. At width 112, the far condition puts the answer token **85–107 positions** before the final query, beyond the maximum **45-position** delay at train width 48. The near condition uses delays **3–25**. The independently generated holdout has 512 pairs per width and placement. Also compare gate-clamped versions of the two fitted bank readers. [Data hashes and registered primary](../../results/general_benchmarks_evidence_loss/ld-rotary-evidence-distance-manifest.json) · [Pair construction and scorer](../../scripts/audit_kam_rotary_evidence_distance.py)

### Distant mirrored recall survives unevenly in both readers

At width 112, the learned and widened readers answered both edits correctly on **95.27% / 93.91%** of near pairs, **89.57% / 89.41%** of middle pairs, and **53.44% / 55.00%** of far pairs. The primary far difference was **−1.56 points**, with joint paired interval **−9.80 to +6.76**, and missed the threshold. K1's far accuracy difference after clamping the bank averaged **0.00 points** for native minus clamped. At width 160, the same pairs scored **58.16% / 58.63%** in the middle placement and **80.27% / 80.20%** in the far placement. That descriptive recovery motivates a fixed-width sweep of block positions using a shared set of prompts and direct inspection of attention to the needed value. [All distances, metrics and ablations](../../results/general_benchmarks_evidence_loss/ld-rotary-evidence-distance-summary.json) · [Raw replay receipts](../../results/general_benchmarks_evidence_loss/ld-rotary-evidence-distance-outcomes.json.gz)

![Two charts. Exact delayed-copy accuracy falls for all four models at 112 and 160 tokens, with wide seed variation. Both matched readers lose mirrored association accuracy as evidence moves farther back at width 112.](figures/rotary-transfer.svg)

## LD00-E003 · Isolate validation checks and accelerator launch overhead

The eager learned bank checks that its internally generated top-four indices are in range. The actual top-four operation already generates indices in the scored width. Compare the existing checked path with the path that retains layout checks and relies on that bound for generated indices. Then compare the same generated-index path against CUDA graph replay. External index checks are outside the tested path. Use identical changing minibatches, weight initialization, optimizer settings, three paired seeds and 1,024 updates. Record separately the graph setup time and the stream elapsed time during the timed loop, including staging copies. Check all optimizer step counters and predeclare validation log-probability and predicted-label tolerances. [Frozen timing and fidelity protocol](../../results/general_benchmarks_evidence_loss/ld-mixed-train-launch-manifest.json) · [Runner](../../scripts/profile_kam_mixed_train_launch.py) · [Paired report](../../scripts/summarize_kam_mixed_train_launch.py)

### Both training loops speed up and a training-time gap remains

| Runtime path | Learned bank median per update | Widened decoder median per update |
|---|---:|---:|
| Checked eager | 3.575 ms | 2.393 ms |
| Generated-index eager | 3.219 ms | 2.393 ms |
| CUDA graph replay | 2.351 ms | 1.110 ms |

The three paired L4 trials recorded **9.97%** median savings from relying on the known range of internally generated top-four indices in eager KAM, ranging **5.04–15.81%**. Graph replay saved another **27.98%** for the learned bank and **53.82%** for the widened control, compared with each generated-index eager path. The paired graph-time ratio was **2.12×** in the median seed, ranging **2.08–2.50×**. Every recorded held-out log probability matched bitwise. The loop includes graph input copies and excludes capture setup. Peak allocation varied with run order in this same-process profile. A memory comparison needs process-isolated trials. These timings cover short synthetic training, with the same L4 type, parameter match, labels and updates. [Numeric timing and fidelity](../../results/general_benchmarks_evidence_loss/ld-mixed-train-launch-summary.json) · [Archived trials](../../results/general_benchmarks_evidence_loss/ld-mixed-train-launch-outcomes.json.gz) · [HPG accounting](../../results/general_benchmarks_evidence_loss/ld-mixed-train-launch-scheduling.txt)

## LD04/LD06-E006 · Localize the positional retrieval trough

Keep a 160-token prompt fixed apart from relocating its twelve-pair association block. Each of 256 new pairs uses the same ordered filler and one answer-bearing edit. Sweep 19 starting positions in five pinned fits per architecture. At the prespecified near, middle and far placements, KAM recovered **89.30%, 60.70%, and 79.30%** of paired answers. The widened decoder recovered **88.67%, 61.56%, and 81.33%**. The far-minus-middle recovery was **+18.59 points [10.08, 27.03]** for KAM and **+19.77 [11.72, 27.97]** for the control, passing in both architectures with five favorable seeds each. The two curves had their minimum at the same placement, with answer delay **87–109** tokens.

At the middle placement, masking the true key and value at the final query in layer two cost **61.88 points** for KAM and **62.58 points** for the widened reader relative to masking an adjacent key and value. The corresponding layer-one effects were below one point. Replacing the rotary phase of only the two true layer-two evidence logits with their near-position phase improved middle paired recall by **34.38 points [29.77, 39.06]** for KAM and **35.70 [30.78, 40.47]** for the widened decoder against the adjacent-edge phase control. The intervention uses known evidence labels and tests the mechanism. The measurement hook preserved native logits exactly. Independently reconstructing attention outputs had maximum deviation **4.53 × 10⁻⁶**. [Frozen sweep and controls](../../results/general_benchmarks_evidence_loss/ld-rotary-placement-sweep-manifest.json) · [Results by layer and head](../../results/general_benchmarks_evidence_loss/ld-rotary-placement-sweep-summary.json) · [Archived replay receipts](../../results/general_benchmarks_evidence_loss/ld-rotary-placement-sweep-outcomes.json.gz)

![At input length 160, both readers have a clear middle-distance retrieval trough and recover at longer delays. Layer-two target phase replacement recovers most of the trough.](../../results/general_benchmarks_evidence_loss/ld-rotary-placement-sweep.svg)

## LD03-E004 · Extend training at fixed unordered-pair coverage

Extend the reversal-exposed modular addition comparison from 40,000 to **120,000** updates. Hold all unordered groups, example order, holdout and optimizer settings fixed. Fit three historical seeds at both coverage levels with the small decoder, widened decoder, frozen-key bank and learned bank. Check the corresponding 40,000-step historical anchors where available. Probe the endpoint Fourier signature by module and compare removals with a norm-matched perturbation and per-key value re-pairing. The exact spectrum proof gives the diagonal consequence of dependence on the sum. The ablations test whether the measured structure contributes to the learned result. [Locked comparison](../../results/general_benchmarks_evidence_loss/ld-modular-exposure-manifest.json) · [Runner](../../scripts/kam_modular_addition_exposure.py) · [Verified spectrum](ModularAdditionSpectrum.lean)

### The additive model is already identifiable at both coverage levels

In the structured hypothesis \(y_{ab}=x_a+x_b\) over the field of 113 elements, a self-pair fixes one coordinate because two has an inverse. Observed edges determine neighboring latent coordinates by subtraction. Each of the six locked fit graphs covers all 113 operands within two hops from a self-pair. The exact reconstruction uses one loop and 112 edges and predicts all **18,831** held-out rows after pooling three seeds at each coverage level. It also recovers freshly permuted latent coordinates. The uniqueness proof assumes the additive-coordinate family, while the trained decoders can represent other rules. [Exact split and reconstruction audit](../../results/general_benchmarks_evidence_loss/ld-modular-coverage-identifiability.json) · [Reconstruction code](../../scripts/audit_kam_modular_coverage_identifiability.py) · [Lean uniqueness theorem](ModularCoverageIdentifiability.lean)

## LD01-E004 · Measure acquisition of hidden regimes and unseen functions

Keep the transition, copy, association and composition tasks. Add a binary latent-state filter and in-context regression with an unseen coefficient pair. Every training batch contains 12 examples per skill. Match rotary positions, architecture families, minibatches, AdamW settings and 4,096 updates across five new paired seeds. The widened decoder has a reserved checkpoint at the learned bank's estimated matrix arithmetic budget. Report the equal-update and estimated equal-arithmetic comparisons separately.

The hidden state of a two-state Markov process generates noisy observable symbols. The model predicts the final active state. The exact Bayes filter uses only the visible emissions with the same hazard and observation model. Enumerating all short hidden paths independently verifies the filter to numerical tolerance. The regression prompt shows seven shuffled points from an affine function and asks for the eighth value. Each demonstration uses lossless digits, and the query input is withheld. An exact interpolation control recovers every target. [Verified binary prediction and update identities](BinaryRegimeFilter.lean) Slope/intercept pairs are disjoint across fit, development, and test. The shift panel uses only steeper slopes for regression and a higher switch hazard with lower emission reliability for the hidden-state task.

Use excess log loss against the prefix filter, and regression squared error divided by the fit population's second moment. A joint positive result needs an excess loss reduction of **0.01 nats** for hidden-regime inference and an NMSE reduction of **0.03** for regression, both on width-80 test data with four favorable seeds and paired upper intervals below zero. Use three consecutive checkpoints to register first threshold attainment, report censored runs, and integrate the skill curves against both update and log-update grids. Score uniform, unigram, bigram, and exact posterior references on transitions. [Locked panels and acceptance rules](../../results/general_benchmarks_evidence_loss/ld-extended-acquisition-manifest.json) · [Training and reference filters](../../scripts/kam_extended_acquisition.py) · [Paired acquisition report](../../scripts/summarize_kam_extended_acquisition.py)

Across all 20 completed fits and five paired seeds, the 80-token test yields K1–T1 **−0.00105 [−0.00555, +0.00337]** excess nats and **−0.05041 [−0.15129, +0.01698]** normalized MSE. The registered joint gate misses. The matched arithmetic checkpoint leaves both intervals crossing zero. Clamping the bank changes these metrics by **+0.000003** and **−0.000012** native minus clamped. On the same labeled budgets, median fitting seconds are **16.646** for K1 and **12.979** for T1. [All six held tasks, shifted outcomes, trajectories and checks](../../scripts/replay_inputs/extended_acquisition_results/README.md)

## LD10-E003 · Separate parameter coordinates from model behavior

Apply function-preserving changes to the fitted bank and attention parameters. A common key translation shifts every score in a query row equally. Reciprocal scaling of query and key preserves their score. With normalized routed weights, a shared value offset can be canceled by a global value offset. Reciprocal gate/value scaling preserves that residual output. These identities apply under the matching score, routing and downstream assumptions in the Lean statements.

In an FP64 replay of ten pinned rotary fits, all **25** parameter transformations retained predicted labels and route sets across **409,600** routed rows. The largest final-logit difference was **3.55 × 10⁻¹⁵**. Scaling the query by four and the key by one quarter preserved the score while multiplying the corresponding directional squared-loss curvature magnitudes by **1/16** and **16**. Thus a curvature number needs a declared parameter coordinate system. [Exact gauge proofs](LearnedBankGauges.lean) · [Replay and parameter sensitivity](../../results/general_benchmarks_evidence_loss/ld-mixed-parameter-symmetries-summary.json) · [Audit code](../../scripts/audit_kam_mixed_parameter_symmetries.py)

## LD10-E004 · Measure gradient noise and route turnover on frozen fits

Evaluate 32 fresh balanced batches of 64 examples on the same checkpoint ages in both architectures. Record the batch-gradient covariance trace and the unbiased squared-mean gradient signal by module. The off-diagonal Gram estimate independently reproduces the bias correction. A nonpositive finite-sample signal estimate leaves the noise-to-signal ratio unreported. Compare disjoint halves to expose sampling variability.

The median attention noise-to-signal ratio across the three seeds grew from **1.73 to 11.67 to 49.63** in KAM and **1.67 to 13.49 to 40.62** in the widened decoder at updates 0, 1,024 and 4,096. The late gate's signal estimate was nonpositive in all three bank fits. On the same diagnostic inputs, **90.5–99.8%** of its top-four support sets changed between updates 1,024 and 4,096 despite wider median absolute routing score gaps later. A margin describes a local route neighborhood at one checkpoint. The measured turnover describes learning across checkpoints. [Gradient and routing receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-gradient-noise-summary.json) · [Estimator and replay](../../scripts/audit_kam_mixed_gradient_noise.py)

## LD04-E007 · Test a position-only correction without evidence labels

Compare 17 fixed policies on 128 new development pairs per width and placement. The choices include native rotary, linear compression of position, and compression that preserves the last 24 relative positions. The two layer scopes are the final layer and both layers. Select one policy shared by both architectures that maximizes 160-token middle recall while staying within two points of each native near placement on development. Freeze its identity before scoring the independent 512-pair test cohorts. The policy uses only input length and layer. All 48-token calls keep their native tables. The fit seeds are reused, and the prompt pairs are independently generated.

Development selected **0.375× linear positions in the final layer**, with **97.97%** pooled middle recall versus **58.52%** for native at 160 tokens. On the independent test, near recall moved **88.01 → 86.84%** for KAM and **87.03 → 84.80%** for the widened decoder at this width. The lower paired bounds for the differences were **−2.58** and **−3.56 points**. Both missed the two-point near guardrail, so the joint deployment gate missed.

| Held-out placement | Learned bank, native → corrected | Widened decoder, native → corrected |
|---|---:|---:|
| 112 tokens, far | 52.19 → 98.09% | 54.57 → 98.75% |
| 160 tokens, middle | 60.27 → 97.66% | 60.47 → 97.58% |
| 160 tokens, near | 88.01 → 86.84% | 87.03 → 84.80% |

The 160-token middle gains met the registered rescue threshold in both readers, with paired intervals **+30.43 to +44.77 points** for KAM and **+32.77 to +41.45** for the widened decoder. The same inference-visible change produced a large shared rescue and a smaller shared near-position cost. A new independent panel is required to assess a near-preserving follow-up. [Frozen candidate grid](../../results/general_benchmarks_evidence_loss/ld-rotary-position-policy-manifest.json) · [Development-only selection](../../results/general_benchmarks_evidence_loss/ld-rotary-position-policy-selection.json) · [Held-out estimates](../../results/general_benchmarks_evidence_loss/ld-rotary-position-policy-summary.json) · [Signed development and test outputs](../../results/general_benchmarks_evidence_loss/ld-rotary-position-policy-outcomes.json.gz)

## LD04-E008 · Confirm tail-preserving rotary compression on fresh widths

Fix the final-layer factor at **0.375** ahead of testing and keep the final 24 positions of relative delay uncompressed. Two positions in the protected tail retain their exact relative phase under the mathematical map. For earlier positions, distance from the boundary is reduced by the same factor, and token order is preserved. The fixed-input model can still redistribute attention mass between recent and older tokens. [Five position-map theorems](TailPreservingPositions.lean)

Evaluate **768** new paired prompts per placement and width, using the same five paired fitted checkpoints from the earlier sweep. In addition to 48, 80, 112 and 160 tokens, test fresh widths **144 and 192**. The registered gate requires a middle recall gain of at least ten points at 160 tokens and a paired lower bound within two points of native near recall at every width in both architectures.

| Held-out middle placement | Learned bank, native → corrected | Widened decoder, native → corrected |
|---|---:|---:|
| 144 tokens | 71.17 → 97.94% | 70.29 → 97.27% |
| 160 tokens | 58.96 → 96.09% | 59.87 → 94.51% |
| 192 tokens | 50.44 → 87.79% | 49.90 → 86.07% |

The 160-token improvements passed with both fit- and episode-resampling intervals **+30.63 to +43.83 points** and **+31.90 to +37.37 points**, respectively. All near lower bounds cleared **−2 points**, with the narrowest margin at width 160 for the widened decoder (**−1.85 points**). At the 192-token far placement, point estimates fell from **66.67 to 57.60%** and **67.29 to 60.83%**, with intervals spanning zero. The registered result establishes a shared synthetic middle-distance rescue with near-position retention. The far placement and transfer to naturally occurring evidence remain separate tests. [Predeclared fixed policy and fresh panel](../../results/general_benchmarks_evidence_loss/ld-rotary-tail-manifest.json) · [Results and guardrails](../../results/general_benchmarks_evidence_loss/ld-rotary-tail-summary.json) · [Signed receipts](../../results/general_benchmarks_evidence_loss/ld-rotary-tail-outcomes.json.gz)

## LD12-E017 · Compare detectors at new drift rates and recurrence

Score the same prefix with stationary diagonal least squares, constant-step and discounted readouts, the original CUSUM reset, a development-retuned CUSUM reset, and an independent detector. The new detector compares two adjacent equal windows. The alternative likelihood integrates independent transition rows for each window, while the reference uses pooled transition counts. Compute the likelihood ratio from raised factorial products. A small path fixture matches sequential multiplication of predictive probabilities. At each four-transition check, a threshold upcrossing can reset the active model to the recent window. Predictions always precede their next labels. Full test prefix edits preserved all earlier predictions and alarm decisions exactly.

Give both detectors the same **12** window/threshold combinations on two separate development panels. Both meet the development retention filters. Retuning selects the original CUSUM settings, **12 transitions and threshold 8**. Window evidence selects **48 transitions and log-ratio threshold 4**.

| Shift in 1,024 unseen episodes | Window evidence minus retuned CUSUM, expected NLL in first 16 after change | Registered result versus stationary |
|---|---:|---|
| 32-transition gradual drift | −0.01046 [−0.01264, −0.00835] | Both improve |
| Rapid return to a previous regime | +0.01966 [+0.01263, +0.02670] | Both miss |
| Weak changes | +0.00080 [−0.00023, +0.00181] | Both miss |
| Prior shift with sharper rows | +0.04732 [+0.04309, +0.05151] | Both improve |

The new detector missed the joint slow-drift and rapid-return gate. In slow drift it improved by **0.08498** nats versus stationary counts and increased retained loss by **0.00301** nats. In rapid return, reset worsened first-16 loss versus stationary by **0.14352** nats under CUSUM and **0.16318** under window evidence. The windowed detector took **47.5–50.8 ms** versus **34.2–37.2 ms** for CUSUM in local single-thread arm64 replay with forecast allocation. The compact detector's three count tables take **384 bytes** per episode, counting only the three matrices. The Lean proof covers exact likelihood updates and reversal. Threshold behavior for repeated overlapping windows is measured by calibration and testing. [Frozen cohorts](../../results/general_benchmarks_evidence_loss/ld-window-evidence-manifest.json) · [Development-only selection](../../results/general_benchmarks_evidence_loss/ld-window-evidence-selection.json) · [Risk and timings](../../results/general_benchmarks_evidence_loss/ld-window-evidence-summary.json) · [Five Lean likelihood theorems](WindowEvidence.lean)

## LD12-E018 · Preserve and reactivate previous regime counts

Keep the original CUSUM alarms fixed across conditions. On each alarm, make a copy of the previous active counts after subtracting the recent window, storing it in up to four slots. Evaluate how well each saved table predicts the same recent observations from its posterior. If the best archive entry exceeds the fresh-window likelihood by the selected margin, merge that entry with the recent counts. An empty archive reproduces the ordinary reset path bit for bit. The one-slot variant stores only the table from the immediately preceding alarm. A separate fixture verified causal prefix invariance.

Select the reuse margin on disjoint recurring and novel development panels. The selected margin is **zero log likelihood units**. On 1,024 new episodes per cohort, with a fixed 32-transition recovery window after the second and third changes, four slots reduce expected NLL versus the same resets by **0.02087 [0.01683, 0.02488]** for exact returns and **0.01395 [0.00985, 0.01813]** for returning regimes with drift. Both pass. The novel-regime error rises **0.00904 [0.00698, 0.01120]**, within the 0.02-nat guardrail. Retained loss matches the same reset path exactly. A fourth slot represents older states more often than a single slot under this eviction policy.

Stationary counts still have substantially lower immediate return loss, by **0.18504–0.18692 nats** versus the four-slot policy. Aggregate expected NLL across the entire episode favors the four-slot policy over stationary by **0.00673–0.01207** nats on the two recurring panels. The extra four tables occupy **512 bytes** per episode alongside the 256 bytes of active and recent count tables. End-to-end arm64 replay, including the common detection pass, takes **67.5–71.4 ms** for four slots versus **37.3–38.4 ms** for one reset pass. This is direct evidence for retaining count state when using these reset triggers. The comparison motivates maintaining a stationary backoff during return. [Locked protocol](../../results/general_benchmarks_evidence_loss/ld-regime-archive-manifest.json) · [Selection](../../results/general_benchmarks_evidence_loss/ld-regime-archive-selection.json) · [Risk and timing results](../../results/general_benchmarks_evidence_loss/ld-regime-archive-summary.json)

## LD00/LD06-E004 · Add product-key and conventional routed comparators

Train K1, product-key memory, selected-expert GELU MoE and a widened decoder on the same balanced task streams and five paired seeds. Stored parameters range from **69,380 to 69,554**. Per layer, candidate and active counts are **32/4** for K1, **56/4** for product-key and **4/2** for MoE. Match labels at the main endpoint and score an additional checkpoint at the preregistered arithmetic estimates. The selected-expert implementation executes the selected projections. CPU fixtures compare product-key choices with materialized concatenated keys and compare selected-only expert values and gradients with the eager all-expert reference. Both passed in the local and HPG environments. Arithmetic estimates omit route search overhead and other listed costs. The 20 GPU fits completed, with independent on-cluster verification. [Frozen accounting and gates](../../results/general_benchmarks_evidence_loss/ld-mixed-routed-baselines-manifest.json) · [CPU smoke](../../results/general_benchmarks_evidence_loss/ld-mixed-routed-baselines-cpu-smoke.json) · [Runner](../../scripts/kam_mixed_routed_baselines.py)

The process-isolated profile repeats the launch workload in fresh processes. The first job stopped during a staged import before training. The corrected retry completed, with bitwise-equal held-out probabilities in all six eager-to-graph comparisons. All 12 profiler workers reproduce their separate timing workers' evaluation records.

### LD00-E005 · Locate the largest operator difference

Median synchronized graph replay took **2.122×** as long for the learned bank as for the widened decoder. The capture-or-loop allocated peaks were **95.22 versus 88.69 MiB** in graph mode and **96.38 versus 88.66 MiB** in eager mode. Steady graph replay allocations were **58.33 versus 58.32 MiB**. Reserved graph memory was **152 versus 150 MiB**. Process isolation removes the earlier order-dependent allocator ambiguity.

The CUDA trace shows a K1-only generic indexed backward kernel at **0.742–1.320 ms per update**, with two launches per update. This kernel accounts for **78.7–86.7%** of the displayed difference in summed device activity. Its module scope remains unassigned. The strict scope transfer from eager to graph covers **9.8–12.5%** of K1 and **21.9%** of widened graph durations. Strictly named bank forward routing contributes **47.3–47.8 μs** per update, of which **about 44.7 μs** comes from top-k gather and sort. These device durations motivate a matched indexed-read gradient intervention. The uninstrumented wall-time ratio is measured separately. [Frozen profile](../../results/general_benchmarks_evidence_loss/ld-mixed-train-operators-manifest.json) · [Isolated memory and traces](../../results/general_benchmarks_evidence_loss/ld-mixed-train-operators-summary.json) · [All 25 receipts](../../results/general_benchmarks_evidence_loss/ld-mixed-train-operators-outcomes.json.gz) · [Runs and initial import failure](../../results/general_benchmarks_evidence_loss/ld-mixed-train-operators-scheduling.txt)

## LD04-E009 · Check the placement trough on natural MuSiQue sources

Freeze **96** unused two-hop questions, half with linked native foils, under the same exact **8,192** token count. The source audit excludes all registered prior question and title keys. For each mirror order, the far, middle and near prompts share the exact token multiset, the original bridge, the ordered non-bridge stream and the ending choices. The original mixed feasibility selector missed the minimum linked sample count. A source-only rerun that considered linked foils first reached 48 examples per group with the same thresholds. Untouched Llama with native Flash is the first test. The registered trough requires both near-minus-middle and far-minus-middle to exceed five points with positive paired lower bounds. Native Flash yielded **1/96, 0/96 and 1/96** joint successes from far to near. Both placement effects missed the gate. Both orders preferred A in **93–95** pairs per placement, and pooled ranking was **50.00%, 53.13% and 53.13%**. This panel leaves natural transfer of the synthetic trough unresolved. [Natural study, feasibility and paired results](LD04_NATIVE_FLASH_PLACEMENT.md)

## LD12-E019 · Keep a stationary forecast alongside the archive

Average the stationary and cached-regime predictors before each observation. After observing the next symbol, update the two weights from their predictive probabilities. A fixed share mixes the posterior weights with equal prior weights before the next prediction. Choose the share using two development panels with a locked early-return allowance. The selected share is **0.04**. The numerical fixture originally caught direct weight rounding after a long likelihood streak. The corrected implementation stores FP64 log odds and passes the finite-product check to **10⁻¹⁰**. The cohort hashes and decision thresholds stayed fixed during the numerical correction.

| Held-out cohort | First 32 after return or later change, difference from stationary | Whole-episode expected NLL difference |
|---|---:|---:|
| Recurring | +0.01553 [+0.01348, +0.01758] | −0.03078 [−0.03322, −0.02842] |
| Recurring with drift | +0.01480 [+0.01256, +0.01707] | −0.03749 [−0.04013, −0.03487] |
| Novel regimes | −0.12017 [−0.12507, −0.11542] | −0.08972 [−0.09350, −0.08596] |

The blend meets all registered thresholds. Its early-return increase stays below the **0.02-nat** allowance in both cohorts, and its overall benefit on novel regimes exceeds **0.02 nats**. The largest retained-loss upper bound is **0.00054 nats**. The no-share control gives exact equal-prior cumulative likelihood in real arithmetic. Lean verifies its posterior update, finite likelihood product and cumulative realized loss excess of at most **log 2** versus either expert. The positive-share test remains empirical. [Locked backoff study](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-manifest.json) · [Development choices](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-selection.json) · [Risk and intervals](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-summary.json) · [Verified no-share comparison](AdaptiveForecastMixture.lean)

![Early and whole-episode paired differences in expected NLL versus stationary counts, with bootstrap intervals for all four policies.](figures/regime-backoff.svg)

## LD12-E020 · Put explicit qualifiers before exact archive execution

Resolve known industrial aliases with explicit predicates for measure, scope and reporting basis. Return a candidate set for an underspecified match and apply the existing archive agreement rule when executing it. Test four unused Philadelphia Fed industrial production and utilization series, **48** monthly addresses and **576** independently cross-checked Python and SQL choice views. The parser and labels were authored in the same workflow, so this cohort tests controlled coverage of source-backed distinctions.

The typed matcher resolved **22 of 24** supported authored forms, proposed no answer for **12** controlled negatives and preserved all **six** correct ambiguity sets. It recovered **264 of 288** paired dated lookups. Forced lexical ranking resolved **20 of 24** supported forms, uniquely accepted all **12** negatives and committed to one candidate for all six ambiguous forms. Two capacity-use paraphrases missed the explicit qualifier vocabulary. On the earlier opened E013 panel, the same matcher still made one false acceptance and preserved only three of four ambiguity sets. Record-title and code lookups remain exact references. [Fresh forms and provenance](../../results/general_benchmarks_evidence_loss/ld-fed-qualifier-fresh-forms.json) · [Archive validation](../../results/general_benchmarks_evidence_loss/ld-fed-qualifier-fresh-archive.json) · [Per-cohort matcher outcomes](../../results/general_benchmarks_evidence_loss/ld-fed-qualifier-matching-summary.json)

## LD12-E021 · Fuse the exact prequential replay

Share recent counts between the detector and archive. Compute the stationary and restored predictive rows only when needed, then emit the weighted forecast in the same pass. Compare with a staged implementation that releases unused detector output before constructing the archive predictions. Across nine cohort/batch cases, alarm and reactivation decisions were identical. Maximum forecast error was **6.66 × 10⁻¹⁶**.

At batch 1,024, warm single-thread arm64 replay including output allocation took **95.1–98.2 ms** fused versus **142.1–153.7 ms** staged, a **32.5–36.2%** savings. The batch-one and batch-32 tests also improved. The fused code uses one full forecast trace and the staged reference uses three live full forecast traces. For 1,024 histories × 352 times × eight labels in FP64, that is **22 MiB versus 66 MiB** of large forecast buffers alone. The fused count tables add **1,024 bytes per episode**, with weights and status bookkeeping separate. [Frozen replay and fidelity rules](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-profile-manifest.json) · [All timing repetitions and equality checks](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-profile-summary.json)

### The CPU replay gain transfers to AMD EPYC

Repeat the same nine paired cases on the HPG AMD EPYC 9655P CPU with one thread. The first run stopped on the full cohort hash. A diagnostic shows that regeneration on x86 produced identical visible tokens for all three panels and a different floating-point cohort hash. The successful retry reads hash-verified token arrays exported from the original arm64 panels. The scorer's inputs are exactly the same in both environments.

At batch 1,024, fused replay took **138.3–141.9 ms** versus **205.9–210.4 ms** staged, reducing median time by **32.5–33.5%**. Batch one improved by **37.2–38.0%**, and batch 32 improved by **32.5–33.8%**. On the AMD CPU every alarm and reactivation decision matched and the largest probability difference remained **6.66 × 10⁻¹⁶**. [Exact-token manifest](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-cross-cpu-manifest.json) · [AMD reproduction](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-cross-cpu-summary.json) · [Both Slurm receipts](../../results/general_benchmarks_evidence_loss/ld-archive-backoff-cross-cpu-scheduling.txt)

## LD00-E006 · Intervene on the indexed value read

Keep the top-four routes, scoring, parameters, seed and batches fixed. Compare native advanced indexing, flattening indices and using `index_select`, and forming weighted routes with additive scatter followed by a matrix multiply. Run each implementation and an independent advanced-indexing repeat in fresh processes. The widened T1 comparator uses the same labels and updates. Test separate FP32 `highest` and `high` matmul settings, with timing measured during uninstrumented graph replay. Register a practical median reduction of at least **10%** with favorable direction in all three seeds and the held-out fidelity gates satisfied.

CPU fixtures compare output, value gradients and route-weight gradients against a native reference on diverse routes, a heavily concentrated support and duplicates within a token. The observed FP32 relative error remained below **1.4 × 10⁻⁶**, and after four paired CPU updates flat `index_select` gave bitwise-identical logits. Scatter–matmul changed the maximum logit by **4.77 × 10⁻⁷** in that short fixture. The Lean result derives the fixed-index value adjoint as the sum of weighted output cotangents for every support, including duplicates, and the route-weight adjoint as a feature inner product. The proof covers exact arithmetic and the fixed route map.

The initial auxiliary GPU micro timing failed inside CUDA capture before training. Its failure is preserved. The two micro-enabled indices are covered by a fit-only retry with the same eager CUDA correctness checks. The other four fit indices completed from the original array. A separate eager CUDA probe times scalar forward and backward with allocation and dispatch included. It uses 12 warm-up steps and five 96-step blocks per route layout and precision. A separate 20-step trace attributes device activity. Its failure boundary and measurement scope are independent of the end-to-end graph fits. [Eager probe lock](../../results/general_benchmarks_evidence_loss/ld-expert-backward-probe-manifest.json) · [FP32 highest CPU check](../../results/general_benchmarks_evidence_loss/ld-expert-backward-probe-cpu-highest.json) · [FP32 high CPU check](../../results/general_benchmarks_evidence_loss/ld-expert-backward-probe-cpu-high.json) · [Eager timing runner](../../scripts/profile_kam_expert_backward_probe.py). [Pinned training and quality protocol](../../results/general_benchmarks_evidence_loss/ld-expert-backward-manifest.json) · [CPU fixture](../../results/general_benchmarks_evidence_loss/ld-expert-backward-fixture-cpu-highest.json) · [Lean adjoints](IndexedValueAdjoints.lean) · [Training runner](../../scripts/profile_kam_expert_backward.py)

### Paired graph training

All six seed-by-precision jobs produced the **30** expected arm receipts. At full FP32 matmul precision, the graph loop fell from **2.538–2.817 ms/update** for native advanced indexing to **1.436–1.448** for flattened `index_select` and **1.343–1.354** for scatter–matmul. Median paired reductions were **44.08%** and **47.82%**, favorable in all three seeds. The replacements still took **1.19×** and **1.12×** the widened decoder's median same-seed time. Scatter–matmul reduced setup-or-loop peak allocation by **4.92 MiB**.

Both replacements missed the prespecified **0.001** maximum held-out log-probability change. At full FP32 matmul precision, maximum changes were **0.00488** for the flattened read and **0.00427** for scatter–matmul. The largest cell-level NLL changes were **0.0000209** and **0.00000525** nats, respectively. The flattened read changed two choices out of **12,288** and scatter–matmul changed zero. The original indexing repeat reproduced all log probabilities bitwise. Under the separate `high` matmul setting, the replacement maximum changes increased to **0.01027** and **0.01492**. These results narrow the training-time gap while leaving its strict probability-fidelity gate open. A checkpointed replay can locate when the fitted paths begin to diverge. For fixed logits, Lean now characterizes the exact maximum log-probability error by the centered span of the per-class displacement. [Fixed-output log-softmax bound](LogSoftmaxOscillation.lean) [Paired timing and fidelity](../../results/general_benchmarks_evidence_loss/ld-expert-backward-summary.json) · [All fit and CUDA fixture receipts](../../results/general_benchmarks_evidence_loss/ld-expert-backward-outcomes.json.gz) · [30 signed log-probability arrays](../../results/general_benchmarks_evidence_loss/ld-expert-backward-logprobs.tar.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ld-expert-backward-scheduling.txt)

![L4 full-precision training speed and maximum held-out log-probability change for both value reads](figures/l4-indexed-read-training.png)

### Isolated eager value-read timing

On the two L4 runs, the generic advanced-index backward kernel alone rose from **157–159 μs** on diverse routes to **1,143 μs** with a concentrated support and **3,434–3,435 μs** when hot IDs repeat within a token. Both alternative operators removed that kernel from these isolated traces. Flattened `index_select` took **0.085–0.105 ms** total per forward/backward iteration, compared with **0.237–3.515 ms** for advanced indexing. Scatter–matmul took **0.077–0.098 ms**. Against FP64 advanced indexing, its largest relative fixture error was **1.49 × 10⁻⁷** with `highest` matmul precision and **3.06 × 10⁻⁴** with `high`. The observed launch and contention costs concern the isolated FP32 operator on one L4. [Both precisions and route layouts](../../results/general_benchmarks_evidence_loss/ld-expert-backward-probe-summary.json) · [Original probe traces](../../results/general_benchmarks_evidence_loss/ld-expert-backward-probe-outcomes.json.gz) · [Slurm receipts](../../results/general_benchmarks_evidence_loss/ld-expert-backward-probe-scheduling.txt)

## LD11-E005 · Test guided ordering on the same complete minibatch multiset

Train KAM and its widened comparator on the six-skill acquisition suite. For each task and seed, generate **512** single-task minibatches of **72** examples at width 48. The 3,072-update order is partitioned into 96-update blocks, with exactly 16 minibatches from each skill per block. Every policy sees exactly the same global sample multiset, and minibatches within each task retain their original order. Record and verify all selected batch IDs.

Compare uniform permutation with a guided order and a permuted-score control. At the start of each block, derive an evenly weighted development loss gradient from fresh 80-token probes and compare it by dot product with the training gradient of the first available minibatch for each skill. The guided order weights available batches using these scores plus a **15%** uniform exploration mixture. The permuted control pays for the same score computations and shuffles the six scores among tasks. Both remain subject to the same per-block quotas. Report training, policy/probe and diagnostic time separately. The independent width-80 acceptance criterion requires guided KAM to lower normalized macro loss by at least **0.02** against both controls, with paired upper bounds below zero and at least four favorable seeds. [Locked panel and policy](../../results/general_benchmarks_evidence_loss/ld-guided-curriculum-manifest.json) · [Runner](../../scripts/kam_guided_curriculum.py) · [Strict receipt and order audit](../../scripts/summarize_kam_guided_curriculum.py)

For two plain gradient steps from the same weights, swapping batches changes the point at which each second gradient is evaluated. If the gradients are affine with linear parts $H_A,H_B$, the exact difference between the two orders is $\eta^2(H_B g_A-H_A g_B)$ at the common starting point. Lean also bounds the swap by local gradient variation along the two visited displacements and checks an example with nonzero orthogonal initial gradients and different second-step outcomes. The statements apply to the plain gradient map with equal learning rates. The measured curriculum uses AdamW and is evaluated separately. [Six exact batch-order theorems](BatchOrderDynamics.lean)


## LD09/LD11-E006 · Replay the optimizer before ranking candidate batches

At 1,024 and 4,096 updates in six pinned sinusoidal four-skill fits, compare the development gradient dot product against the linearized effect of each candidate's actual AdamW displacement. The update-aware score subtracts the displacement from a step with zero current gradient. The comparison uses identical checkpoint weights and minibatches with either restored moments or fresh optimizer state. Train-candidate, development and test generator streams are distinct. The audit evaluates **12 checkpoints**, **96** four-candidate windows and **384** held-out episodes at each width. The one-step CPU implementation uses single-tensor AdamW. [Protocol and checkpoint pins](../../results/general_benchmarks_evidence_loss/ld-adamw-candidate-ranking-manifest.json) · [One-step replay](../../scripts/audit_kam_adamw_candidate_ranking.py)

With restored moments at update 4,096, development score rank correlations were **0.808 KAM** and **0.842 widened**. The two rules chose the same winning candidate in **79.2%** and **83.3%** of windows. Correlations with realized width-80 test improvements were **0.500 / 0.442** for raw gradient scores and **0.417 / 0.500** for update-aware scores. Selecting the update-aware candidate changed mean held-out improvement by **+0.0000268 nats [−0.0001777, +0.0003143]**. The crossed paired interval resamples fit seeds, windows and task-stratified test episodes. [Ranking results](../../results/general_benchmarks_evidence_loss/ld-adamw-candidate-ranking-summary.json) · [Six signed receipts](../../results/general_benchmarks_evidence_loss/ld-adamw-candidate-ranking-outcomes.json.gz)

Restoring AdamW moments improved the mean incremental gain across uniformly averaged candidates by **0.01289 nats [0.00478, 0.02317]** relative to fresh optimizer state. Relative to untouched weights, the corresponding improvement was **0.01178 [0.00323, 0.02196]**. For the raw-gradient-selected candidate, the incremental improvement was **−0.000228 [−0.00659, +0.00621]**. This diagnostic measures one-step outcomes in the earlier sinusoidal model. The six-skill rotary curriculum compares full fitted trajectories, independent test outcomes and scheduling cost. [Paired state analysis](../../results/general_benchmarks_evidence_loss/ld-adamw-candidate-state-effect.json) · [State-effect calculation](../../scripts/summarize_kam_adamw_state_effect.py)


## LD12-E022 · Replicate causal backoff on continuous regression

Use four visible features, a known Gaussian observation variance and three independent 1,024-episode test cohorts with recurring, drifting-return and novel coefficient regimes. Predict before each target arrives. The stationary predictor uses one online ridge state. The reset and four-snapshot archive predictors share the same causal alarm stream. A predictive-density mixture weights the stationary and archive forecasts using a hazard chosen on three disjoint development panels. The six-cell search selected **0.04**. Prefix mutation, shared alarm, sliding ridge and predictive likelihood identity checks passed. A clean replay reproduced every non-timing result exactly. Lean verifies the weighted rank-one inverse, predictive mean and predictive leverage updates under positive precision and denominator. With a strictly positive ridge penalty, removing a row that actually belongs to the fit retains a positive denominator. [Gaussian ridge update](GaussianRidgeUpdate.lean) [Study lock](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-backoff-manifest.json) · [Development decision](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-backoff-selection.json) · [Runner](../../scripts/kam_prequential_gaussian_backoff.py)

The blend changed conditional-mean MSE in the first 32 steps after the second and third changes by **−0.12230 [−0.13403, −0.11064]** for exact returns and **−0.12274 [−0.13664, −0.10896]** for drifting returns, relative to stationary ridge. On novel episodes the overall change was **−0.39085 [−0.41031, −0.37175]**. The largest upper bound on late MSE in unchanged episodes was **0.000056**, within the **0.015** tolerance. All registered gates passed. Intervals pair independent episodes within each cohort. [Held-out results and exact means](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-backoff-summary.json)

Using the same alarms, the archive alone changed early exact-return MSE by **−0.00226 [−0.00730, +0.00339]** versus reset-only and raised early drifting-return MSE by **+0.02119 [+0.01625, +0.02658]**. The blend's overall MSE was **0.01080** higher than reset-only on novel episodes. Persistent predictor state occupied **160 / 1,066 / 2,143 / 2,311 bytes per episode** for stationary, reset-only, archive and blend. The measured mixture weighting time of **13.4–13.7 ms** for 1,024 × 288 observations starts with precomputed component forecasts. A matched stationary–reset blend will test the incremental contribution of the stored snapshots under Gaussian and heavy-tailed noise.


## LD12-E023 · Compare archive and reset at the same mixture weight rule

Use fresh cohorts with exact returns, drifting returns and novel coefficient regimes. For each regime, pair 1,024 test feature and coefficient paths with Gaussian and Student-t(3) observation noise of the same population variance. Training here is predict-before-update online ridge. All arms use the same Gaussian predictive model, including under heavy-tailed noise. Two stationary–adaptive blends differ only in whether the adaptive predictor can restore one of four stored snapshots. They share alarms, windows and the weight-update rule. Disjoint development data selected hazard **0.04** for both blends from the same six choices. [Locked design](../../results/general_benchmarks_evidence_loss/ld-gaussian-matched-blend-manifest.json) · [Frozen hazard selection](../../results/general_benchmarks_evidence_loss/ld-gaussian-matched-blend-selection.json) · [Matched runner](../../scripts/kam_gaussian_archive_matched_blends.py)

| Contrast, archived minus reset blend | Gaussian | Student-t(3) |
|---|---:|---:|
| Exact return, first 32 steps after later changes | −0.01034 [−0.01269, −0.00786] | −0.00867 [−0.01106, −0.00625] |
| Drifting return, first 32 steps after later changes | +0.01390 [+0.01046, +0.01770] | +0.01423 [+0.01090, +0.01777] |
| Novel regime, overall | +0.00600 [+0.00454, +0.00765] | +0.00726 [+0.00566, +0.00895] |

The effect is in conditional-mean MSE, with paired episode intervals within each panel. The exact-return gate of **0.01** passed under Gaussian noise. Both drift upper bounds exceeded the **0.015** allowance. All unchanged-episode retention checks passed. In both noise conditions, the reset blend retained a large advantage over stationary on novel regimes, reducing overall MSE by about **0.375**. The incremental value of the snapshots depended on the form of the return. The next mechanism to test is whether a causal check can distinguish an exact return from a shifted return before accepting a snapshot. [Held-out results](../../results/general_benchmarks_evidence_loss/ld-gaussian-matched-blend-summary.json) · [Six signed paired outcome panels](../../results/general_benchmarks_evidence_loss/ld-gaussian-matched-blend-outcomes.json.gz)


## LD08-E003 · Measure how strongly routing geometry reaches the predictions

For top-four dot routing, the conditional Fisher within fixed support is the covariance of temperature-scaled selected keys under their route weights. In the same hidden coordinates, compare its leading four directions with the output-predictive Fisher directions and rank-matched random directions. Build directions on disjoint development episodes. Test equal-norm positive and negative perturbations on independent delayed-copy and association episodes using three pinned seeds in both fixed-key and learned-key banks. Intervene either on the router query alone or on the whole final-token hidden state entering the bank. [Protocol](../../results/general_benchmarks_evidence_loss/ld-route-predictive-alignment-manifest.json) · [CPU replay](../../scripts/audit_kam_route_predictive_alignment.py)

For the registered final learned-bank association case in the first block, routing-Fisher edits changed the top-four set on **13.15%** of evaluations versus **8.28%** for random edits. Mean route total variation was **0.02471 versus 0.01076**. The output KL increment was **1.335 × 10⁻⁸ nats [4.959 × 10⁻¹⁰, 3.575 × 10⁻⁸]**, below the **10⁻⁵** gate. The route subspace captured **10.58%** of output Fisher trace. Matched whole-hidden output-Fisher edits gave **5.351 × 10⁻⁴ nats** of predictive KL. Router-only perturbations also left predictions bitwise unchanged at zero-gate initialization. The results separate measurable control of selected routes from their weak mediation of output predictions in this experiment. [Full metrics and primary decision](../../results/general_benchmarks_evidence_loss/ld-route-predictive-alignment-summary.json) · [Signed outcome records](../../results/general_benchmarks_evidence_loss/ld-route-predictive-alignment-outcomes.json.gz)

Lean proves the fixed-support quadratic equals a weighted sum of pairwise squared score changes. With positive normalized weights it vanishes exactly when the selected scores shift by a common scalar. An empirical perturbation can change membership, which is measured separately. [Fixed-support proof](ConditionalRouteFisher.lean) · [Axiom audit](../../results/general_benchmarks_evidence_loss/conditional-route-fisher-lean-verification.txt)


## LD12-E024 · Require agreement with the recent tail before restoring a snapshot

Keep the reset detector, four-slot archive, candidate ranking and mixture hazard **0.04** fixed. After a positive archival Bayes factor, compare the selected snapshot's and the observed 14-point tail's ridge centers. Measure squared disagreement using their summed posterior covariance. The statistic is an empirical compatibility score. An excluded snapshot remains available until replacement. Across six disjoint development panels, none of eight thresholds met every point criterion. The prespecified minimax-excess fallback yielded a cutoff of **12**. Freeze it before the six fresh Gaussian and Student-t(3) test panels. The all-accept control reproduced the prior ungated implementation bitwise, and prefix-truncation and full receipt replays passed. [Design and data pins](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-acceptance-manifest.json) · [Development grid](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-acceptance-selection.json) · [Runner](../../scripts/kam_gaussian_archive_acceptance.py)

| Gated archive minus no-archive blend, conditional-mean MSE | Gaussian | Student-t(3) |
|---|---:|---:|
| Early exact return | −0.00813 [−0.01030, −0.00586] | −0.00419 [−0.00773, −0.00008] |
| Early drifting return | +0.01117 [+0.00861, +0.01386] | +0.01527 [+0.01208, +0.01869] |

The exact-return effects missed the required **0.010** benefit under both noise laws. The **0.015** drift upper bound cleared only under Gaussian noise. Novel and unchanged-episode guardrails passed, with higher novel error than the no-archive blend in both cases. The gate accepted **3,980 of 4,126** positive proposals and later admitted five previously denied slot versions. Exact and drifting returns had overlapping score distributions, which limits this hard threshold as a reuse rule. [Held-out comparisons and score overlap](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-acceptance-summary.json) · [Six signed test outcomes](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-acceptance-outcomes.json.gz)


## LD01-E005 · Recover the natural next-byte learning curves

Reconstruct all eight archived validation ages from **1 million to 50 million** training bytes for 30 pairs of approximately 10M-parameter decoders. The fixed-key KAM arm and the widened dot decoder share the historical TinyStories V2 source, byte tokenizer, training-order seed and supervised exposure. At each age, score the same 16 validation windows with **2,048** next-byte labels. The original final test uses 16 separately pinned windows. These are historical matched-budget package comparisons conditional on the two fixed evaluation panels. [Original 128-byte benchmark protocol](GENERAL_BENCHMARKS_PROTOCOL.md) · [All eight ages and archive fingerprints](../../results/general_benchmarks_evidence_loss/ld-tinystories-legacy-curves.json)

| Historical endpoint | Fixed-key KAM mean NLL | Widened dot mean NLL | Paired KAM minus dot, nats/byte |
|---|---:|---:|---:|
| Validation, 1M training bytes | 1.82666 | 1.53338 | +0.29328 [+0.28403, +0.30191] |
| Validation, 50M training bytes | 0.79590 | 0.74454 | +0.05136 [+0.04816, +0.05453] |
| Final test | 0.77978 | 0.74267 | +0.03711 [+0.03394, +0.04005] |

Widened dot had lower loss in every seed pair at every recorded age and on final test. Final geometric-mean byte perplexity was **2.1810 versus 2.1015**, and bits per byte were **1.1250 versus 1.0714**. On HPG, six final models each reloaded strictly twice from different constructor RNGs with bitwise-identical CPU logits on the original panels. Historical saved weights cover selected and final states. A fresh holdout across intermediate ages requires a new fit with intermediate snapshots. [Weight reload audit](../../results/general_benchmarks_evidence_loss/ld-tinystories-legacy-reload.txt) · [Reconstruction and checkpoint runner](../../scripts/audit_kam_tinystories_checkpoint_reload.py)


## LD00-E007 · Localize when exact value reads diverge during training

Replay the registered full-FP32 seed **917611** that had the largest held-out probability difference. Retain eight ages from updates 3 through 1,024 under advanced indexing, its process-isolated repeat, flattened indexing and scatter–matmul. Swap only the value-read forward or adjoint at fixed weights, compare free versus reference-pinned routes in short restored branches, and measure log-probability, route and parameter differences. The diagnostic revisits the original seed and panel to locate divergence. CPU fixtures recover exact dyadic values and adjoints with repeated IDs and bitwise-equal flat forward values. The locked replay is queued on one non-Bala NVIDIA L4. [Protocol and original result pins](../../results/general_benchmarks_evidence_loss/ld-expert-path-localization-manifest.json) · [CPU fixture](../../results/general_benchmarks_evidence_loss/ld-expert-path-localization-fixture-cpu.json) · [Replay runner](../../scripts/audit_kam_expert_path_localization.py)


The four restored model histories reproduced the native repeat bitwise. The new flat-index run differed from its archived counterpart by at most **2.34 × 10⁻⁵** with identical choices, and the scatter–matmul run reproduced its earlier array bitwise. At fixed reference weights, changing the flattened read alone gave exact logits at all eight sampled ages. Changing its adjoint alone produced value-parameter update differences of **3.73–7.45 × 10⁻⁹** across the tested checkpoints, while the flattened forward with the native adjoint was exact in the four one-step checks. Short restored forks from updates 3 and 896 showed no membership changes at the sampled endpoints and a maximum log-probability difference of **1.08 × 10⁻⁶** after 32 steps. [Four verified histories and controlled replay](../../results/general_benchmarks_evidence_loss/ld-expert-path-localization-outcomes.json.gz)

| Width-80 association, at 1,024 updates | Flattened | Scatter–matmul |
|---|---:|---:|
| Changed top-four membership out of 81,920 token–layer calls | 15,964 (19.49%) | 18,037 (22.02%) |
| Maximum log-probability change, common advanced-index evaluator | 0.003092 | 0.002267 |
| Maximum change after forcing reference membership and order | 0.000950 | 0.000720 |
| Maximum effect of reordering unchanged sets | 0.000000477 | 0.000000477 |

No membership changes were observed on the same association panel through update 512. At update 896 the alternatives changed **10.23%** and **8.02%**. The route-forcing intervention accounts for much of the late output difference on this panel at fixed weights. The result comes from the seed selected for localization and leaves a residual under common routes. Lean gives a conditional finite trajectory bound that accumulates each step's implementation defect after multiplication by subsequent local amplification factors. Routing membership is certified when the allowed margin loss stays strictly below the reference margin. The replay measured outcomes of the interventions. A numerical certificate would require bounds on updater variation and route margins. [Computed paired summary](../../results/general_benchmarks_evidence_loss/ld-expert-path-localization-summary.json) · [Four probability arrays](../../results/general_benchmarks_evidence_loss/ld-expert-path-localization-logprobs.tar.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ld-expert-path-localization-scheduling.txt) · [Training stability proof](RoutedTrainingStability.lean)

### Route changes extend beyond the smallest cutoff gaps

Across all 16 batch-by-layer cells at ages 896 and 1,024, changed routes had lower median reference gaps than unchanged routes. At 1,024, within-cell order statistics establish that at least **4,793/15,964** flattened-index changes and **7,064/18,037** scatter changes crossed a reported reference gap of at least **0.05** raw score units. For exact top-four selection over the same support IDs, the observed crossing requires a score-displacement span at least as large as that gap. These lower bounds concern one seed and the stored cell medians. A token-level risk curve requires a trace of reference gaps and paired score displacements for every example. [Reconstructed bounds](../../results/general_benchmarks_evidence_loss/ld-expert-route-margin-summary.json) · [Archive replay](../../scripts/summarize_kam_expert_route_margins.py)

## LD07-E004 · Test whether learning-rate gains need the bank's backward path

Repeat static top-four versus dense-to-sparse routing crossed with base and threefold bank learning rates. Use five fresh paired seeds, the same labeled minibatches within each seed and an independent 1,024-episode panel per skill and width. All fits execute 4,096 updates and use full FP32 matmul precision. Evaluate at top four before and after disabling both bank residuals. In a fifth arm, use the threefold annealed configuration and detach only the input to each bank during training. The backbone's ordinary residual remains connected and the bank's forward computation is unchanged at the same weights. With a nonzero fixture gate, the transformation preserved every bank gradient bitwise while removing its direct query gradient.

The registered width-48 association accuracy improvement for threefold versus base bank learning rate within the annealed schedule must clear **2 points**, a positive crossed lower bound and **four of five** favorable seeds. Separately require an incremental bank-clamp loss penalty of **0.005 nats** under the same seed and interval rules. Report the detached arm, performance under both bank clamps, parameter-update norms and selected key/value gradient coverage. The former factorial used a separate high-matmul setting and different data. [Frozen replication](../../results/general_benchmarks_evidence_loss/ld-warmup-replication-manifest.json) · [Experiment runner](../../scripts/kam_mixed_warmup_replication.py)


## LD00/LD01-E006 · Time the original TinyStories architectures on the same L4

Use three paired fresh initializations of the original fixed-key KAM and widened dot models near ten million parameters. Within each seed, stage the same TinyStories byte windows, then run **12** warm-up updates and **three blocks of 32 timed updates** per model. Preserve the original BF16 autocast, AdamW, gradient clipping, 128-byte context and 16-sequence batch. Report synchronized wall time, CUDA-event time, allocation, and corpus setup separately. Strict CPU reloads passed for both models and the fixed bank keys remained identical after the smoke updates. The source audit verified 124 historical Python files against the pinned snapshot.

Reserve fresh **256-window validation and 256-window test** panels for the subsequent quality study. Windows are physically disjoint within each split and from its legacy windows, with distinct 129-byte contents across the new and legacy windows. The timing pilot uses training windows for fitting and leaves both quality panels unscored. HiPerGator array **53639785** completed all three paired tasks on the non-Bala allocation. [Manifest and dataset hashes](../../results/general_benchmarks_evidence_loss/ld-tinystories-l4-pilot-manifest.json) · [CPU fidelity fixture](../../results/general_benchmarks_evidence_loss/ld-tinystories-l4-pilot-cpu-fixture.json) · [Timing runner](../../scripts/profile_kam_tinystories_l4_pilot.py)


All runs used NVIDIA L4 with the two arms timed on the same device. Across three seeds, median synchronized wall throughput was **8,870 versus 203,707 labels/s** for fixed-key KAM and widened dot, a ratio of about **23×**. Median peak allocated memory was **316 versus 373 MiB**, and peak reserved memory was **358 versus 438 MiB**. Linear projection to 10 million labels gives **18.8 minutes versus 49 seconds** for the resident fit loops. Those projections exclude holdout scoring and checkpoint writing. The measured gap applies to this historical implementation, BF16 recipe and 4,096-support bank. A controlled follow-up below attributes most of the observed fixed-key training time to the historical eager routing diagnostics. [Paired device results](../../results/general_benchmarks_evidence_loss/ld-tinystories-l4-pilot-summary.json) · [Signed timing receipts](../../results/general_benchmarks_evidence_loss/ld-tinystories-l4-pilot-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ld-tinystories-l4-pilot-scheduling.txt)

## LD01-E007 · Fit three new TinyStories pairs at fixed byte exposure

Train the two historical architectures on the same ordered windows within each of three fresh seeds. Freeze **4,883 updates**, or **10,000,384 labeled bytes**, and validate the training-data fingerprints at seven checkpoint ages from initialization to the final state. Score the 256-window validation panel at every fixed age. Score the frozen test panel at the fixed final state, after saving it, without choosing checkpoints by validation. The primary is the paired difference in next-byte NLL. Collect byte perplexity, bits per byte and exact next-byte accuracy.

The resume check starts from the one-million-byte checkpoint. It clones the sampler, optimizer, model and random states, compares four restored steps against uninterrupted continuation, and separately tests a deterministic split continuation. Neither resume branch reads test bytes. Both architecture fixtures passed locally and in HiPerGator's CPU environment. Completed fit receipts bypass repeat evaluation; an interrupted fit can restart at initialization with the same fixed data and endpoint. Fits use 30-minute fixed-key KAM and eight-minute widened-dot reservations, projected from the timing pilot. [Frozen fits](../../results/general_benchmarks_evidence_loss/ld-tinystories-fresh-10m-manifest.json) · [CPU and replay fixture](../../results/general_benchmarks_evidence_loss/ld-tinystories-fresh-10m-cpu-fixture.json) · [Fit and resume runner](../../scripts/kam_tinystories_10m_fresh.py)

## LD00-E008 · Test a scale-normalized cutoff margin

Keep the original exact top-four selector. Add a training-only squared hinge on the fourth-minus-fifth score gap divided by the within-row score span, with a floor of **10⁻⁶**. Training uses full gradients through the numerator and scale. A zero-weight fixture reproduced model state, optimizer state, selected routes and logits bitwise in both indexed read paths. The positive hinge fixture produced nonzero bank-key gradients. Lean proves common-shift invariance, positive-scale invariance when the floor is inactive or scales with the scores, and a fixed-floor counterexample. A finite sum of squared deficits bounds the count of rows that miss the target by a given amount on a measured panel. For independently bounded additive score errors, strict pair ordering holds for every perturbation exactly when the raw cutoff gap exceeds twice the error bound. A larger normalized gap can still admit a reversal under the same absolute error budget. This gives a reason to measure score displacement alongside normalized gaps. [Exact margin and deficit proofs](NormalizedRouteMargin.lean)

The first development stage uses two seeds and 512 updates to shortlist two of four positive margin recipes against the loss-zero controls. A second stage uses different seeds, new data and 1,024 updates to freeze one recipe. Candidate selection prioritizes quality and occupancy guardrails, then lower route disagreement and measured time. Only the sealed choice advances to an independent five-pair test with equal labels and highest FP32 matmul precision. The held-out gate requires **25%** lower advanced-versus-flattened route disagreement and favorable direction in **four of five** pairs. Both the standard and crowded association panels keep separate NLL, accuracy and slot-occupancy guardrails. [Frozen schedule and gate](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-manifest.json) · [Local CPU parity](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-cpu-fixture-local.json) · [HPG CPU parity](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-cpu-fixture-hpg.json) · [Runner](../../scripts/kam_expert_margin_training.py)


### First development screen

The loss-zero arms disagreed on **2,635 of 61,440** width-80 association token–layer routes across the two development seeds at 512 updates. The four positive recipes produced **4,678**, **11,770**, **12,632** and **21,161** disagreements in registered ranking order. All passed the development quality and slot-occupancy guardrails. The locked rule retained the gap floors **0.06** and **0.03**, both at penalty weight **0.20**. Their pooled rates were **7.61%** and **19.16%** versus **4.29%** without the penalty. They each improved one seed. These are screening outcomes. The second development stage uses new seeds and minibatches, and its data remain separate from the final test. [Sealed shortlist and signed screening receipts](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-screen-selection.json) · [GPU accounting](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-screen-scheduling.txt)

### Independent development calibration

At 1,024 updates on the two new development seeds, the two loss-zero read paths differed on **34 of 81,920** width-80 association token–layer routes. The **0.06** floor differed on **25,816 of 81,920** and passed the development quality and slot-occupancy guardrails. The **0.03** floor differed on **29,304 of 81,920** and failed the occupancy guardrail. Neither recipe reduced disagreements in either seed. The locked selection advanced the **0.06** floor at weight **0.20** to the five-pair final test **53640834**. All five jobs completed and passed artifact verification on HPG, where the final aggregate is stored. [Calibrated selection and signed receipts](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-calibration-selection.json) · [GPU accounting](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-calibration-scheduling.txt)

In the advanced-indexing read, the selected penalty increased the median normalized gap from **0.0255–0.0303** across seeds to **0.0772–0.0865**. The median score displacement span between the two read paths also increased, from **2.54 × 10⁻⁵–5.58 × 10⁻⁴** to **0.690–1.369**. The fraction of sampled routes certified by a strict raw gap exceeding the displacement span fell from **99.61–99.95%** to **7.76–30.22%**, over **4,096** sampled routes per seed. Displacement here compares two trained trajectories and includes effects accumulated during optimization. [Per-seed gaps and displacement](../../results/general_benchmarks_evidence_loss/ld-expert-margin-training-calibration-selection.json)

## LD04-E010 · Qualify a causal native-bridge control before measuring positions

The preregistered test required 20 development and 32 evaluation relation paths after excluding previously used examples. A reciprocal MuSiQue construction yielded zero development paths and one evaluation path. A broader typed 2Wiki construction filled the quotas and preserved each prompt's token multiset by exchanging the relation-bearing anchor with an irrelevant index note. In blind review, all **80** rendered variants pointed to their programmed endpoint and only **6 of 20** questions had clear answer support in all four variants. Flags included incompatible chronology, unsupported terminal facts and ambiguity. Explicit endpoint correspondence is easier to verify than support for the requested answer.

A second screen preserved native facts and removed the earlier bridge in the control. Out of **10,428** strict source candidates, **14** eligible distinct paths remained in development and **21** in evaluation, against the respective **20** and **32** targets. A new 20-question blind review found the expected intact endpoint on **16**, the exact intact answer span on **9**, and insufficiency after bridge withholding on **20**. Seven questions were unflagged across both states. Both versions remain unsuitable for the registered placement claim. No model scoring ran. The source-only records give the next corpus expansion a measurable eligibility and review target. [Aggregate counts and source pins](../../results/general_benchmarks_evidence_loss/ld-native-bridge-calibration-feasibility.json) · [Aggregate replay](../../scripts/summarize_kam_native_bridge_feasibility.py)


## LD00-E009 · Isolate the historical TinyStories router overhead

Replay one pinned pilot seed and its training windows in five fixed-key KAM arms. Cross the original generated-index range check with a checked-shape path that omits the device min/max synchronization after exact top-four selection. Cross that factor with advanced versus flattened value reads. A fifth arm retains native validation and indexing and runs the historical routing-statistics calculation only when diagnostics are requested. The other four arms retain eager statistics. Preserve the original BF16 recipe, optimizer and data. Measure synchronized training blocks separately from one instrumented update, with separate scopes for routing, route statistics, value read, backward and optimizer.

The CPU fixture preserved exact same-weight route IDs, weights, logits, loss and all **43** gradient tensors when computing the statistics on demand. It also preserved explicitly requested diagnostics and found bitwise fit-output parity after four updates for all five arms. The input fingerprint uses only training data. The single-L4 attribution run completed as **53640405**. [Pinned replay](../../results/general_benchmarks_evidence_loss/ld-tinystories-bottlenecks-manifest.json) · [CPU parity](../../results/general_benchmarks_evidence_loss/ld-tinystories-bottlenecks-cpu-fixture.json) · [Profiler](../../scripts/profile_kam_tinystories_bottlenecks.py)

The L4 replay increased median throughput from **8,303 to 184,226 labels/s**, or **22.19×**, by computing statistics only when requested. Synchronized wall time fell from **246.67 to 11.12 ms per update**. Peak allocated memory rose from **316.04 to 338.23 MiB**. The separately instrumented update recorded **6,144 versus zero** per-row uniqueness calls and **25,442 versus 695** device events. In the same controlled run, removing the generated-index range check, flattening the value gather, or doing both changed total throughput by **−1.39%, +0.06%, and +0.18%**, respectively, with eager diagnostics active.

![Throughput and peak allocated L4 memory for the five historical TinyStories training paths. Routing statistics on demand had 22.19 times the median throughput of the original path.](figures/tinystories-routing-diagnostics.png)

The requested-statistics path preserved same-weight routes, weights, logits, loss and **43/43** gradient tensors bitwise. It also reproduced explicitly requested diagnostics and all probe log probabilities and routes after **56** matched updates. Combining the flattened gather and range-check change shifted a probe log probability by up to **0.0750** after the fit. The widened dot arm reached **203,707 labels/s** for that seed in the separate pilot, versus **184,226** here with on-demand diagnostics. The present comparison uses one fit seed and training-only batches. Full-length checkpoint parity is a separate validation step. [Paired timing and numerical results](../../results/general_benchmarks_evidence_loss/ld-tinystories-bottlenecks-summary.json) · [Signed results](../../results/general_benchmarks_evidence_loss/ld-tinystories-bottlenecks-outcomes.json.gz) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ld-tinystories-bottlenecks-scheduling.txt)

## LD00/LD01-E011 · Check on-demand diagnostics over the full TinyStories fit

Replay the three fixed-key KAM fits from LD01-E007 with the same seeds, ordered minibatches, frozen data panels and **10,000,384** labeled bytes. The only implementation change computes routing statistics when requested. The original fits and the replay use separate run directories. The parity collector waits for all six successful L4 jobs, then compares canonical tensor digests at all seven ages, exact validation and fixed test metrics, and both resume checks. The CPU fixture used training windows and matched all **46** model tensors at all seven short fixture ages. HiPerGator accepted the three replay tasks as **53641003**. [Frozen protocol](../../results/general_benchmarks_evidence_loss/ld-tinystories-lazy-10m-manifest.json) · [CPU fixture](../../results/general_benchmarks_evidence_loss/ld-tinystories-lazy-10m-cpu-fixture.json) · [Replay and parity checker](../../scripts/kam_tinystories_10m_lazy.py)

## LD00-E012 · Batch exact distinct counts for explicit routing diagnostics

Sort support IDs across each row, count unequal neighbors, and add one for a nonempty row. Preserve the zero-width case and cast the integer counts at the same point as the original calculation. Lean verifies that the resulting integer is the exact number of distinct IDs for every nondecreasing permutation, including repeated IDs and empty rows. The benchmark isolates explicit diagnostics under this replacement. [Exact row-count proofs](SortedRouteCount.lean)

On one ARM64 CPU thread, all **816** full diagnostic dictionaries agreed across the registered fixture matrix. Finite outputs and signed zeros matched exactly, and NaNs matched by position. At **3,072 rows × four support IDs**, median wall time fell from **9.581 to 0.157 ms**. At **8,192 × four**, it fell from **25.219 to 0.327 ms**. At **one row × four**, the medians were **0.055 and 0.054 ms**. The test includes scalar outputs and timing-block allocation costs. The same opt-in replay ran as **53641346** on an L4. [Timing and fixture results](../../results/general_benchmarks_evidence_loss/ld-vectorized-route-diagnostics-cpu-fixture.json) · [Pinned experiment](../../results/general_benchmarks_evidence_loss/ld-vectorized-route-diagnostics-manifest.json) · [Operator benchmark](../../scripts/profile_kam_route_diagnostics_vectorized.py)

On that L4, all **306** full diagnostic comparisons agreed using fixed dyadic weights. At **32 rows × four**, median synchronized time fell from **1.503 to 0.366 ms** on the hotspot pattern. At **3,072 × four**, it fell from **115.58 to 0.45 ms**. At **8,192 × four**, it fell from **307.32 to 0.41 ms**. A single row took about **0.35–0.37 ms** in both paths. The timing covers one explicit reporting call, with host scalar retrieval included. [Device and wall-time results](../../results/general_benchmarks_evidence_loss/ld-vectorized-route-diagnostics-l4-summary.json) · [GPU accounting](../../results/general_benchmarks_evidence_loss/ld-vectorized-route-diagnostics-scheduling.txt)

## LD00-E013 · Group explicit diagnostic transfers to the host

Use the same batched distinct counts in both paths. Retrieve the seven floating-point summary scalars in one transfer and keep the used-support count in a separate exact int64 transfer. The host uses the original division for token-to-support ratios. The CPU and L4 fixtures checked complete diagnostic dictionaries, signed zeros, nonfinite values and large integer conversion. All **876** local CPU, **876** HiPerGator CPU and **366** L4 comparisons agreed under the fixture contract. CPU timing was mixed at this scale.

On the same L4, grouped transfer reduced synchronized reporting time by **7.8–10.0%** over six paired workloads. Every one of the **54** measured blocks favored grouping. Medians fell from **0.3740 to 0.3382 ms** for one diverse four-ID row, **0.3605 to 0.3304 ms** for **3,072 × four**, and **0.3685 to 0.3398 ms** for **8,192 × four**. The measurement covers a requested diagnostics call after the prior batched-count optimization. [Frozen protocol](../../results/general_benchmarks_evidence_loss/ld-grouped-route-diagnostics-manifest.json) · [CPU parity](../../results/general_benchmarks_evidence_loss/ld-grouped-route-diagnostics-cpu-fixture.json) · [Paired L4 blocks](../../results/general_benchmarks_evidence_loss/ld-grouped-route-diagnostics-l4-summary.json) · [Slurm accounting](../../results/general_benchmarks_evidence_loss/ld-grouped-route-diagnostics-scheduling.txt)

## LD00-E014 · Test a guarded top-four selector in the small decoder

Scan 64 materialized FP32 scores on CPU, keep the leading five and accept the first four when the selected scores and cutoff are strict. Delegate ties, nonfinite scores and unsupported layouts to the reference. A lazy negative view is explicitly delegated because the logical scores differ from the stored bytes. Gather selected values and scatter the same first-order cotangent back to the input positions. The two Lean theorems establish uniqueness of selected membership under strict separation and uniqueness of order under strict selected scores. [Exact ranking conditions](StrictTopKCertificate.lean)

The corrected fixture reproduced selected IDs, value bits and score-gradient bits in **17** cases. At the branch level it reproduced routes, values, gradients and parameter updates in **40** matched optimizer steps. Three generated decoder fit pairs also matched final routes, logits and parameter state across **76** matched steps. At **1,024 × 64** independent scores, the corrected two-thread screen took **277.4 versus 175.7 µs** for native and guarded forward plus backward. At one row the same comparison was **10.35 versus 16.31 µs**. Full-step paired timings varied across the shared-host repetitions. [Corrected screen](../../results/general_benchmarks_evidence_loss/ld-small-top-four-screen.json) · [Research selector](../../scripts/kam_guarded_top_four.cpp) · [Fixture and timing runner](../../scripts/profile_kam_small_top_four.py)

A separate replay supplied recorded native IDs to both the weight and value paths while retaining score formation, softmax, backward and AdamW. Across two thread counts and three fresh generated seeds, **912** per-step comparisons reproduced routes, logits, gradients, model tensors and AdamW state bitwise. With two threads, precomputed IDs saved **213–331 µs per step** across seeds, and two of three seeds exceeded twice their paired median absolute deviation. The guarded selector cleared that requirement in zero of three. With one thread the guarded selector saved **7.1–8.9%**, with all three seeds clearing the registered timing gate. Host load rose during replay, so these timings guide a controlled-host replication before adopting a broader path. [Recorded-index protocol](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-oracle-manifest.json) · [Paired timing and parity](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-oracle-summary.json) · [Archive verifier and replay](../../scripts/replay_kam_generated_top_four_oracle.py)

### Independent AMD EPYC replication

HiPerGator ran four fresh generated seeds on an AMD EPYC 9655P, with both physical cores in the same NUMA domain. The first allocation, **53643186**, stopped at the placement check before model or timing work. Retry **53643461** retained the frozen protocol. Across both thread counts, **1,216** stepwise comparisons and **288** timed final states matched bit for bit, including the route, logits, gradients, model tensors and AdamW state.

At one thread the guarded selector saved **8.0–11.0%** across seeds. At two threads it was **0.2–5.8%** slower with the specialized path active throughout. The precomputed-index control saved **16.0–19.7%** at two threads and improved every paired block. It cleared both the per-seed jitter rule and the **5%** practical floor across all four seeds. This control measures the opportunity for a faster parallel selector by passing in the recorded native routes. [Frozen x86 protocol](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-oracle-x86-manifest.json) · [Timing and exact parity](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-oracle-x86-summary.json) · [Independent audit](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-oracle-x86-verification.json) · [Both Slurm attempts](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-oracle-x86-scheduling.txt)

## LD00-E015 · Test two-worker guarded selection under a fixed CPU allocation

Compare native top-four, the serial guard, a two-worker row-split guard, and recorded native indices on four new generated fits. HiPerGator task **53644359** completed in **32 s** on two distinct AMD EPYC 9655P cores in the same socket and NUMA domain. The guard passed **41** adversarial operator cases, **912** stepwise comparisons and **192** final model and optimizer comparisons bitwise. Each timed block used the same seed, observations, update schedule and ordered routes.

Median step-time savings for the parallel guard were **4.57–8.87%** against native top-four and **6.09–8.44%** against the serial guard. **One of four** seeds cleared the full gate. The gate required at least nine of twelve positive paired blocks and median savings greater than twice the paired median absolute deviation against both baselines, with a **5%** floor against native. The recorded native-index control cleared its jitter rule on all four seeds and saved **17.47–21.27%**. This was a shared-node generated fit. [Frozen experiment](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-parallel-x86-manifest.json) · [Paired timing and fidelity](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-parallel-x86-summary.json) · [Independent audit](../../results/general_benchmarks_evidence_loss/ld-generated-top-four-parallel-x86-verification.json) · [Replay verifier](../../scripts/replay_kam_generated_top_four_parallel_x86.py)

## LD00-E016 · Speed up exact key lookup in the bounded byte store

Search the unpadded key span in the existing byte buffer, then check row alignment and the full padded key. The store layout, writes, reads, and retained-state allocation are shared with the scalar row scan. On local ARM64, the short-key search cut median event time by **49.22–58.47%** at 131 slots across six generated seed and input-mode cells. A separate padded-key buffer search preserved fidelity and made the same benchmark slower.

Independent HiPerGator CPU job **53645852** ran four new seeds on one AMD EPYC 9655P core, with **6,144** exact stepwise checks per candidate. The short-key search cut paired median time by **53.53–56.64%** at 131 slots and won every paired block in all eight primary cells. The full-padded search was **45.65–50.23%** slower in those EPYC cells. Timed events included decoding, writing, and reading, with a separate mode that also included encoding.

A local timing check on **48** authenticated fit and development cases matched **31,680** event receipts and exact state images. The short-key search cut paired median wall time by **39.97–47.97%** across both phases and both input modes. These are bounded-store timings against the existing row scan. The source replay used only writer inputs. [Timing and verification](../../results/general_benchmarks_evidence_loss/ld-bounded-key-lookup-summary.json) · [Exact event benchmark](../../scripts/replay_kam_bounded_key_lookup.py) · [Slurm receipt](../../results/general_benchmarks_evidence_loss/ld-bounded-key-lookup-epyc-scheduling.txt)

![Paired EPYC event times for row scan, padded-key search and short-key search, alongside ARM64 savings in authenticated revision histories](figures/bounded-lookup.png)

## LD06-E010 · Test whether native text benefits from learned support assignment

Train one common byte decoder per seed on a public TinyShakespeare snapshot and freeze it. Fit top-four KAM and a two-matrix SiLU MLP at the same residual site, with **6,145** learned parameters and **524,288** training-byte labels per branch. The split uses separate speaker groups and speech documents, with exact duplicate window exclusion. Five paired fits used the fixed final checkpoint. The development seal verified the intervention before opening the **20,480** test labels from **160** speeches and **28** speaker groups.

Swap ordered top-four IDs with those of a different speech within the same current byte and 16-position band. Keep each recipient’s routing weights, and match the residual norm and displacement against four controls whose directions are orthogonal to the native read. The donor assignment covered **20,433** test labels and changed the unordered support set in **53.84–69.87%** of eligible positions across seeds. The rotation preserves the unweighted route histogram. The observed weighted-mass total variation was **0.83–1.60%** across seeds. The maximum direct-FP32 versus locked-FP64 NLL difference was **3.27 × 10⁻⁶** nats. [Donor rotation proof](CyclicDonorRotation.lean) · [Matched displacement proof](MatchedDonorChord.lean)

| Frozen test contrast | Difference in nats per byte | Crossed paired 95% interval | Favorable fits |
| --- | ---: | ---: | ---: |
| Native MLP minus native KAM | −0.003678 | [−0.004965, −0.002132] | 0/5 |
| Donor swap minus equal-angle control | +0.000024 | [−0.000131, +0.000159] | 3/5 |
| Donor swap minus native assignment | +0.000181 | [−0.000011, +0.000371] | 4/5 |

Each gate required at least **0.01 nats/byte**, a positive lower bound and four favorable fits. The MLP had lower loss in every paired seed. Both causal contrasts missed the specificity gate even with frequent changes to selected support sets. The experiment applies to the shared frozen backbone, the two fitted residual branches, and this held-out speaker split at 128 bytes. Bucket matching preserves route histograms while context-to-route combinations can move outside those observed in training.

The two-thread CPU run took **29.26 s** for the five paired fits and provenance checks, **1.98 s** for development verification and **1.55 s** for the held-out scorer. Median branch optimizer throughput was **456,822 KAM** and **531,997 MLP labels/s**. The branch timing excludes the common backbone and feature capture. [Frozen data and recipe](../../results/general_benchmarks_evidence_loss/ld-tinyshakespeare-support-manifest.json) · [Fit-only fixture](../../results/general_benchmarks_evidence_loss/ld-tinyshakespeare-support-cpu-fixture.json) · [Held-out results](../../results/general_benchmarks_evidence_loss/ld-tinyshakespeare-support-summary.json) · [Seal and audit](../../results/general_benchmarks_evidence_loss/ld-tinyshakespeare-support-audit.json) · [Replay runner](../../scripts/kam_native_support_study.py)

## LD12-E025 · Fuse the Gaussian archive forecasts at the same decisions

Replay the original three Gaussian regression cohorts at batches **1, 32 and 1,024** with the locked mixture hazard **0.04**. Compare staged scoring with a single fused loop using either all archive candidates or only occupied slots. All nine cohort–batch cells reproduced conditional means and realized log density exactly, with identical alarms and reactivations. Mutating the unobserved suffix preserved every earlier result. A real tie among eligible slots kept the earliest occupied slot. An empty archive resumed from the recent tail.

At 1,024 histories and 288 steps, simultaneous full FP64 forecast buffers fell from **13.5 to 4.5 MiB**. This counts forecast arrays and excludes predictor state, scratch arrays and process memory. On single-thread ARM64, medians in milliseconds for staged, dense fused and occupied-only fused were **195.70 / 189.61 / 190.53** for returns, **209.60 / 208.41 / 215.36** for drift and **219.70 / 225.20 / 228.25** for novel regimes. Selecting only occupied slots removed **70–71%** of candidate solves at the largest batch and ran slower than dense fusion there. Timing direction also varied across repetitions. The measured improvement is forecast-buffer storage with exact decisions on the same input stream. [Frozen reference and replay protocol](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-manifest.json) · [Timings and equality checks](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-summary.json) · [CPU runner](../../scripts/profile_kam_gaussian_archive_fusion.py)

### Cross-CPU replay of identical observations

HPG job **53640826** replayed the exact frozen input arrays on one AMD EPYC 9655P core using NumPy 2.3.2 and MKL 2024.2.2. Both fused paths reproduced the staged x86 means and log densities exactly in each of the nine cohort–batch cases. Alarms and reactivations matched across both CPUs. The largest cross-platform differences were **2.13 × 10⁻¹⁴** in mean and **7.73 × 10⁻¹⁴** in log density, below the frozen **2 × 10⁻¹¹** tolerance. Mutating the unobserved suffix preserved the causal prefix.

On that allocation, median staged, dense fused and occupied-only wall times at 1,024 histories were **240.91 / 234.19 / 232.27 ms** for returns, **241.60 / 233.92 / 232.20 ms** for drift, and **243.18 / 237.89 / 235.00 ms** for novel regimes. Both fused paths saved **8.5–13.8%** at batches 1 and 32. At batch 1,024 dense fusion saved **2.17–3.18%**, and using only occupied slots saved **3.36–3.89%**, relative to the same-machine staged path. Full-batch timing remained mixed on ARM64. [Exact-input cross-CPU protocol](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-cross-cpu-manifest.json) · [Parity and timing](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-cross-cpu-summary.json) · [CPU accounting](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-cross-cpu-scheduling.txt)

Pairing each fused timing with its staged timing in the same measurement block gives the same speed direction in all **126** EPYC comparisons across the two fused paths. At batch 1,024, occupied-only beat dense fusion in **20 of 21** blocks, with median paired savings of **0.82–1.35%** across cohorts. Each cohort retained a positive median after removing any one block. On ARM64 at that batch, dense and occupied-only beat staged in **13 of 21** and **12 of 21** blocks respectively. The dense median could change sign after removing one block in two cohorts. These are repeated measurements within each allocation. The stable cross-CPU outcome is the smaller forecast buffers and matching decisions. [ARM64 timing blocks](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-summary.json) · [EPYC timing blocks](../../results/general_benchmarks_evidence_loss/ld-gaussian-archive-fusion-cross-cpu-summary.json)

## LD06/LD12-E026 · Qualify a publisher revision panel for persistent support

Treat each feature, browser and support field as a typed address. An eligible target changes between adjacent published MDN Browser Compatibility Data packages while its exact query stays fixed. Require an unchanged sibling browser for that feature and an unchanged sibling feature for that browser, with both control assertions distinct from the old and new target assertions. Use singleton statements with an explicit `false` or an exact numeric `version_added`. Package publication time determines when the catalog assertion becomes observable. Browser release dates describe a separate field. [Pinned MDN data schema](https://github.com/mdn/browser-compat-data/blob/cc5f86f4d93622286605af51caad680fe19f28ef/schemas/public.schema.md) · [Pinned browser release schema](https://github.com/mdn/browser-compat-data/blob/cc5f86f4d93622286605af51caad680fe19f28ef/schemas/browsers-schema.md)

Verify **60** official release archives and assign each feature family to only one split, starting with the newest split. The basic matched screen found **62, 42 and 54** changed addresses from **30, 29 and 31** fit, development and evaluation families. The three family minima were **40, 24 and 32**. Evaluation covered nine publication blocks against an eight-block minimum. Exact numeric-to-numeric changes numbered **4, 0 and 7**. These are source eligibility counts. The strict release-matched sham and shared-upstream grouping can remove additional rows, so the initial ranges stopped before fitting. [Signed package pins and eligibility counts](../../results/general_benchmarks_evidence_loss/ld-bcd-revision-qualification.json) · [Reproduction audit](../../scripts/audit_kam_bcd_revision_capacity.py)

A qualified panel can separate catalog revision memory from a fixed language prior by presenting byte-identical queries after old and new states. The proposed control has the same persistent write stream and budget but compresses its state through a local MLP. Same-store dot lookup and exact typed lookup give additional comparisons. Swapping two active payloads tests address-specific dependence while the matched unused-slot swap controls for a state edit. The predeclared follow-up covered 122 pinned releases, with upstream coalescing, genuine same-release sham updates and independent exact lookup defined as prerequisites for fitting. [Expanded source qualification plan](../../results/general_benchmarks_evidence_loss/ld-bcd-revision-expansion-plan.json)

The expanded audit verified all **122** packages and their pinned source revisions. After reserving each namespace family to one split, **50 fit**, **26 development**, and **83 evaluation** families cleared the basic count gates. Joining families that share a source file, normalized upstream specification document or web-feature tag reduced the pre-exclusion upper bounds to **3, 2 and 4** independent components. Two implementations agreed on these counts. Restricting links to exact candidate paths gave an optimistic sensitivity of **21, 17 and 37**, still below the fit and development minima of **40 and 24**. The bound ended qualification before the sham and oracle stages. The next source audit uses Debian Snapshot’s historical package indexes and their archive timestamps. [Verified stop receipt](../../results/general_benchmarks_evidence_loss/ld-bcd-revision-expansion-qualification.json) · [Independent component counter](../../scripts/replay_inputs/bcd_revision_expansion/verify_component_bounds.py) · [Debian Snapshot service](https://snapshot.debian.org/)

## LD12-E027 · Bound stored states for exact revision readout

Encode a catalog snapshot once and use the same stored state to answer every address query. If the decoder recovers every field in two distinct snapshots, those snapshots must have distinct stored states. Lean bounds the number of snapshots that a decoder can recover perfectly on any finite panel by its number of distinguishable states. For a fully crossed panel with `m` independent binary revisions, exact recovery requires at least **2ᵐ** states. This counts all retained side information visible to the decoder. A natural catalog can exhibit correlated revisions, and its observed snapshots supply the relevant panel for the general bound. [Finite-state proof](RevisionStateCapacity.lean)

## LD06/LD12-E028 · Authenticate and qualify Debian package revision controls

The `contrib` pilot used nine effective imports grouped in three separate time windows. It verified **18** signed sid and trixie release envelopes and checked digest and size for **54** Packages and Sources indexes. The altered-cleartext control failed signature verification. The archive import determines when a record becomes visible in the study, and the signed Release Date records when the repository metadata was generated. [Debian Snapshot service](https://snapshot.debian.org/) · [Debian archive index definitions](https://www.debian.org/doc/manuals/debian-faq/ftparchives.en.html) · [Archive signing keys](https://ftp-master.debian.org/keys.html)

Two parsers agreed on **6,073** exact package-version keys. The strict source join admitted **5,636**. Of **144** changed target address-block pairs, **34** had both a distinct unchanged alternate codename and a genuine same-block update to a disjoint source family. The early, middle and late groups contributed **0, 32 and 2** retained pairs. They came from only **four** coalesced target families and **two** publication blocks. No alternate-architecture control met the same conditions.

An independent SQLite replay agreed on all **170** matched previous, current, sham, no-op and withheld views. Their visible inputs were byte-identical within each comparison. This establishes that the controls and version oracle work on the pilot. The sample size ended qualification before fitting. A prospective expansion to `main` uses additional publication blocks and retains the independent source-grouping requirement. [Authenticated pins and pilot results](../../results/general_benchmarks_evidence_loss/ld-debian-snapshot-revision-source-pilot.json)

## LD12-E029 · Calibrate exact scoring on the five revision views

The previous, sham and unchanged-write views accept the old value. The true edit accepts the revised value, and the withheld view accepts absence. The query and visible suffix are byte-identical. With this label pattern, a stateless old-value rule attains **60%** average per-view accuracy. A stateless decoder with the same random seed across views cannot get both the old and revised values correct.

For independent draws from one stateless output distribution, the joint success probability is `pOld³ × pNew × pAbsent`. Lean proves the sharp bound **27/3125 = 0.864%**, achieved by allocating probabilities **3/5, 1/5 and 1/5**. With positive gold probabilities, mean negative log-likelihood across the five views is at least **0.95027 nats**. The product bound applies when the draws are independent and the decoder sees the same observable input and available side information. Joint exact accuracy and per-view metrics therefore test different properties. [Five-view scoring proof](RevisionFiveView.lean)

The generated scorer reproduced the **60%** per-view and **zero** joint exact rates of a constant old-value baseline, the log-loss floor and the perfect typed oracle. It preserves infinite loss for an impossible gold. The fixture also rejects reuse of source groups across target and sham roles and shares positive multiplier draws across paired contrasts, with independent weights for seeds, source groups and publication blocks. [Generated scoring fixture](../../results/general_benchmarks_evidence_loss/ld-revision-five-view-metrics-fixture.json) · [Reproduction](../../scripts/audit_revision_five_view_metrics.py) · [Crossed-factor reweighting](https://arxiv.org/abs/1106.2125)

## LD06/LD12-E030 · Verify an equal-budget generated revision comparison

Give each arm **2,560 retained bits** and an **eight-byte** write ceiling per observation. Exact keyed lookup, hard radial and hard dot share one record store and payload readout. A local recurrent MLP consumes the same event bytes and stores its finite state under the same budget. On eight generated episodes the exact and routed stores agreed on **160** queries including **48** abstentions. The fixture checked **16** update-locality cases, eight matched payload swaps and exact MLP state reloads. Equal-norm keys gave the same ranked results for dot and radial. An unequal-norm case reproduced the radial result using scaled dot with the key-norm bias. [Generated smoke results](../../results/general_benchmarks_evidence_loss/ld-persistent-revision-generated-smoke.json) · [Fixture and initial comparison](../../scripts/replay_inputs/persistent_revision_generated/protocol.md)

A fit-only engineering test matched the number of observations across all five views and trained the initial MLP for **96** updates on eight generated episodes. It produced **0/40** exact fit views. Presence accuracy was **32/40**, the score obtained by always reporting presence on these examples. The training and deployment paths agreed on the retained bytes. The learning baseline needs further calibration before the natural comparison. [Generated fit-only result](../../results/general_benchmarks_evidence_loss/ld-persistent-revision-mlp-fit-canary.json) · [Fit reproduction](../../scripts/replay_inputs/persistent_revision_generated/persistent_fit_smoke.py)

## LD06/LD12-E031 · Qualify the signed Debian main archive for a follow-up study

Authenticate **46** release envelopes from **23** effective imports. The **92** required indexes deduplicated to **58** verified objects totaling **618,626,900** compressed bytes. Independent exact version extraction agreed on **1,672,022** typed index keys and excluded **190** ambiguous records. The registered oracle and byte-equality checks passed for all **90,880** previous, revised, sham, unchanged-write and withheld views.

| Source split | Matched addresses | Coalesced target groups | Publication blocks | Family-disjoint witnesses | Witness blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit | 558 | 228 | 5 | 69 | 5 |
| Development | 928 | 392 | 4 | 140 | 4 |
| Evaluation | 16,690 | 4,574 | 11 | 830 | 9 |

The registered source gates passed. The witness subset uses each coalesced source group once across target and sham roles and across all phases. The archive scope is `main`, `amd64`, and fixed package-version fields with a stable alternate codename control. Source qualification precedes model-input materialization, scope checks on all background records, and the development-only check of statistical power. [Authenticated source and witness receipts](../../results/general_benchmarks_evidence_loss/ld-debian-snapshot-main-source-expansion.json)


## LD06/LD12-E032 · Verify the bounded revision codec on signed fit and development inputs

The registered materializer excludes evaluation source groups from the complete writer history, including prefills and the common visible suffix. It authenticated **558 fit** and **928 development** cases with **132 writer events** and a **32-record suffix** per view. The independent readback checked all **7,430** views and confirmed that the fit and development observations have disjoint source families. [Materialization and readback](../../results/general_benchmarks_evidence_loss/ld-debian-snapshot-fit-development-materialization.json) · [Signed-source replay](../../scripts/replay_kam_debian_snapshot.py)

The binary store uses a shared **256-byte** observation envelope and **131** fixed slots, totaling **29,737** retained bytes. The generated adapter replay passed **660** raw-versus-padded state checks and matched **528** version-one Put transitions. The delete operation clears the whole target row and preserves an alternate codename. All signed fit and development views fit the envelope, and every occupied row matched the exact typed map. Maximum observed package and Version lengths were **51** and **52** bytes. Model evaluation across the archive remains sealed. [Signed fit and development codec replay](../../results/general_benchmarks_evidence_loss/ld-debian-revision-fit-development-codec-replay.json) · [Bounded codec](../../results/general_benchmarks_evidence_loss/ld-debian-revision-bounded-codec-smoke.json) · [Generated delete replay](../../results/general_benchmarks_evidence_loss/ld-debian-revision-delete-adapter-smoke.json) · [Bounded codec proof](BoundedRevisionCodec.lean) · [Suffix-preservation proof](PersistentRevisionDelete.lean)

## LD06/LD12-E033 · Separate retained information from learned decoding

An affine sign certificate decoded all **40** original fit views from the trained serialized state and query. It used exact integer margins for all **17** outputs. The fit rows had no conflicting state-query signatures. Lean proves that conflict-free observation fibers admit a deterministic decoder and that invertible coordinate standardization preserves the exact affine score family. The fit experiment establishes finite-panel feasibility. [Fit diagnosis](../../results/general_benchmarks_evidence_loss/ld-generated-revision-retained-diagnosis-summary.json) · [Margin certificate](../../results/general_benchmarks_evidence_loss/ld-generated-revision-retained-diagnosis-margin-certificate.json) · [Readout and scaling proof](RevisionReadoutScaling.lean)

A separate generated experiment sealed **12** fits before building **64** test episodes whose query keys were disjoint from fit and development. The three paired seeds used **256** updates of **40** views and a **320-byte** retained-state budget. The original learned writer, raw append and query-only control each solved **0/64** complete five-view cases per seed. The preregistered raw-append improvement was zero.

The original held-out observations had **18–23** conflicting state-query signatures per seed. Raw append removed the collisions while yielding no correct payload in its exact views. On the same append state, typed query conditioning yielded **32/64**, **29/64** and **33/64** complete cases and found all withheld abstentions. Exact typed lookup solved all **64** cases per seed. One original held-out byte state differed in batched and serialized execution. The decision agreed. Retention and readout are both plausible failure points, and the typed-conditioned learner leaves room for a better held-out comparison. [Frozen protocol](../../results/general_benchmarks_evidence_loss/ld-generated-revision-retained-holdout-protocol.json) · [Held-out results](../../results/general_benchmarks_evidence_loss/ld-generated-revision-retained-holdout-summary.json) · [Replay and access audit](../../scripts/replay_kam_generated_revision_retained_holdout.py)

## LD05/LD12-E034 · Check virtual-package cues for independent temporal variation

A source-only probe used the first signed transition in fit and in development, with no evaluation indexes opened. An unversioned virtual-package name can refer to multiple declared providers or a concrete package of the same name. The probe counts satisfiers within the restricted sid main amd64 records. [Debian Policy on virtual packages](https://www.debian.org/doc/debian-policy/ch-relationships.html#virtual-packages-provides)

The fit and development transitions contained **2,443** and **1,447** cues with one stable provider whose concrete Version changed. Those rows represented **366** and **205** distinct concrete providers. The corresponding stable raw source counts were **259** and **128** before upstream coalescing. The Rust package namespace supplied **2,121** and **1,174** of the cues. The two transitions had **zero** and **three** changes of unique provider. A future uncertain-address panel needs provider and cue-family separation, ambiguity checks, and explicit controls for version-derived text. [Fit/development source probe](../../results/general_benchmarks_evidence_loss/ld-debian-virtual-package-source-probe.json) · [Source-probe replay](../../scripts/audit_debian_virtual_package_cues.py)


## LD06/LD12-E035 · Isolate slot selection from arbitrary payload copying

Use fresh generated keys and independently remapped payloads. Fix the **320-byte** retained append state, **eight-byte** per-write ceiling, and training schedule across three paired seeds. Seal all **nine** trained components and their fixed development diagnostics before building **32** final cases in two payload remaps. Cross exact or learned routing with exact byte copying or one of two parameter-matched learned readers. [Frozen protocol](../../results/general_benchmarks_evidence_loss/ld-generated-revision-slot-copy-protocol.json) · [Fit seal](../../results/general_benchmarks_evidence_loss/ld-generated-revision-slot-copy-fit-seal.json) · [Independent split-access audit](../../results/general_benchmarks_evidence_loss/ld-generated-revision-slot-copy-access-audit.json)

With the exact slot supplied, reading its payload in isolation beat the full-context learned reader by **17.58 percentage points** on exact present payloads, with paired **95% interval 8.07–26.82** and positive differences in all three seeds. This passed the primary gate. Even with the exact slot, the isolated learned reader recovered **106–125 of 256** payloads per seed, while exact byte copy recovered **256/256**. Exact slot and byte copy solved all **32** complete paired-remap cases.

For the preregistered routing diagnostic, the learned key-only scorer found **254–256 of 320** exact slots, including **zero of 64** latest revised slots in every seed. A separate development check found negative fitted position weights in all three seeds. When the old and revised rows had equal key and occupancy features, that term ranked the older row first. The next matched generated study tests a constrained recency signal and late distractors with copying held fixed. [Paired test](../../results/general_benchmarks_evidence_loss/ld-generated-revision-slot-copy-summary.json) · [Development recency audit](../../results/general_benchmarks_evidence_loss/ld-generated-revision-slot-copy-development-recency.json) · [Replay verifier](../../scripts/replay_kam_generated_revision_slot_copy.py)


## LD06/LD12-E036 · Compare latest-write routing under fresh key and decoy distributions

Fix the append state and direct byte copy. Compare an unrestricted positional coefficient, a positive coefficient, and a key scorer with latest-write tie-breaking in three paired fits. The independent key splits include repeated writes, tombstones and restorations. The shifted split uses late distractor keys that differ by one bit. [Frozen comparison](../../results/general_benchmarks_evidence_loss/ld-generated-revision-latest-event-manifest.json) · [Fit seal](../../results/general_benchmarks_evidence_loss/ld-generated-revision-latest-event-fit-seal.json)

All three learned routers found **144/144** latest slots per seed across repetition, tombstone and restoration in the shifted split. The registered tie-break advantage over the unrestricted scorer was **0 pp**, with paired interval **[0, 0]**. It missed the gain gate. The unrestricted coefficient was positive in every seed on this panel, compared with the negative coefficients in the earlier development diagnosis.

For never-observed keys, all learned routers found exact null on **48/48** in-distribution cases per seed and **0/48** shifted cases. Pooled shifted false-presence counts were **118/144** for tie-breaking, **120/144** for the positive coefficient, and **123/144** for unrestricted recency. A wrong tombstone can suppress an answer without selecting exact null. Exact typed lookup found all expected null routes in both splits. The immediate question is whether identity verification can reject a near-decoy answer while preserving valid latest writes and preventing stale matching records. [Sealed paired endpoint](../../results/general_benchmarks_evidence_loss/ld-generated-revision-latest-event-endpoint.json) · [Verification and timing](../../scripts/replay_kam_generated_revision_latest_event.py)


## LD06/LD12-E037 · Check whether identity verification avoids false presence

Train the learned router on disjoint generated keys and calibrate its score threshold on a separate panel. Evaluate hard identity verification, calibrated abstention, their relevant exact controls and the unrestricted route on fresh keys. Keep the direct payload copy fixed. [Frozen protocol](../../results/general_benchmarks_evidence_loss/ld-generated-revision-typed-top1-manifest.json) · [Calibration seal](../../results/general_benchmarks_evidence_loss/ld-generated-revision-typed-top1-calibration-seal.json) · [Independent replay](../../scripts/replay_kam_generated_revision_typed_top1.py)

Across three seeds on **48** shifted never-observed cases, the unrestricted router returned **132** false presences in 144 decisions, the development-calibrated variant returned **29**, and verifying the proposed typed key returned **zero**. The guard's paired reduction against unrestricted was **91.67 percentage points [84.03, 97.92]**. The guard retained the unrestricted router's **563/576** exact known latest slots. Exact latest lookup recovered **576/576**.

The typed check guarantees key identity. The forced stale-record fixtures show that it can still accept an earlier matching record when a later write changes its presence. An exact latest scan restored parity against exhaustive lookup. The exhaustive reference ran **3.89–4.72×** faster than learned top-one verification in 40-query CPU batches. Canonical addresses therefore use exact latest lookup as the engineering reference. The unresolved learning question concerns partial or noncanonical cues. [Sealed endpoint](../../results/general_benchmarks_evidence_loss/ld-generated-revision-typed-top1-endpoint.json) · [Stale-record fixtures](../../results/general_benchmarks_evidence_loss/ld-generated-revision-typed-top1-prefit-stale-fixture.json) · [Typed identity and latest-write proof](RevisionExactGuard.lean)


## LD08-E004 · Test fixed-work matrix-free Fisher estimation

Construct a centered predictive-Fisher factor without forming a wide dense Jacobian covariance. On **27** generated float64 cases the matrix-free products matched the dense operator, with maximum relative error **1.69 × 10⁻¹⁵**. The fixed two-pass solver missed every clear-gap subspace fidelity gate. Top-rank overlap was **98.81–99.82%** and operator-relative Ritz residual was **2.74–7.34%**. At width 256 the run saved **73–84%** paired wall time against the exact solvers. The accuracy gate prevents adopting that fixed schedule. Near or repeated boundary eigenvalues did not identify a stable top-four subspace. [Frozen fixed-run inputs and replay](../../scripts/replay_inputs/generated_fisher/README.md) · [Fixed-run verification](../../scripts/replay_kam_generated_fisher.py)

## LD08-E005 · Confirm an adaptive residual and separation gate

Use the original generated fixtures to select a maximum of six range steps and a **0.25%** residual cutoff. Freeze this selection before generating **24** confirmation cases with a separate seed set. Accept only after a residual and probabilistic complement check. Otherwise finish with the exact factor solver, including earlier work in timing. Lean proves the coordinate residual-to-complement bound given explicit spectral separation. The numerical replay audits the realized bounds against the exact generated operator. [Calibration and confirmation replay](../../scripts/replay_inputs/generated_fisher/README.md) · [Spectral-separation proof](SpectralGapResidual.lean)

The adaptive solver accepted all **six** wide-gap cases with overlap **99.9979–99.9999%** and used exact fallback on all **18** medium, small or tied cases. Its maximum relative operator error was **1.90 × 10⁻¹⁵**. At width 384 the accepted wide-gap path reduced paired wall time by **61.9–66.0%** and tracked peak allocations by **26.9–53.2%** versus the two exact solvers. Width-384 fallback ranged from **3.1%** to **53.8%** extra wall time. Timings used one BLAS thread on a shared CPU. Allocation tracking covers Python and NumPy allocations. [Independent confirmation audit](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-adaptive-verification.json) · [Full timing receipt](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-adaptive-summary.json.gz)


Across the equal-weight width-384 mix, summing each case's median timing gave **3.61%** lower wall time versus exact dense covariance and **4.69%** higher wall time versus the exact factor solver. The approximate branch ran in **25%** of cases. At the observed branch costs, matching the exact factor solver requires about **30.2%** acceptance. These estimates describe the archived mix. [Recomputed mixed-workload costs](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-adaptive-mixture-cost.json) · [Calculation](../../scripts/replay_inputs/generated_fisher/adaptive/audit_mixture_cost.py)

## LD08-E006 · Test the adaptive solver on a frozen matched decoder pair

Use one generated-only KAM and widened dot pair at 4,096 updates and freeze the existing solver settings. Estimate the leading Fisher subspace from fresh probes at the final query position after the first decoder block. Measure paired predictive KL under signed norm-0.25 displacements on independent transition and association episodes. The equivalence band is **±5%**. The transfer rule requires approximate acceptance and equivalent effects for both architectures on both tasks. [Frozen setup and replay](../../scripts/replay_inputs/generated_fisher_actual_model/README.md)

KAM accepted the approximate solve for both task families and met the independent predictive-KL equivalence criterion. The relative interval was **−0.1582% to +0.0622%** for association and **−0.0000873% to +0.0000558%** for transition. Widened dot used exact fallback for both tasks because the exterior bound remained inconclusive even though the exact subspaces were identifiable. The registered two-arm transfer gate failed. This single-pair check measures diagnostic fidelity and acceptance coverage. [Verified endpoint](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-actual-model-summary.json)


## LD05/LD12-E038 · Qualify signed package synopses for uncertain-address routing

Use the existing Debian fit and development roster. Require the same short synopsis on both sides of the signed update, normalized synopsis uniqueness in the scoped catalog on both dates, a minimum of four words, and no complete literal package or source name or Version string in the query. The source-level filters retained **366/558 fit** and **749/928 development** cases. **333** fit and **550** development rows also passed the digit-free check. Unique normalized wording identifies a literal registry match. Further work must check what can be inferred from ambiguous or changed wording. [Debian description field](https://www.debian.org/doc/debian-policy/ch-controlfields.html#description) · [Source qualification and restrictions](../../results/general_benchmarks_evidence_loss/ld-debian-synopsis-roster-summary.json)

Among the earlier source-family-disjoint witnesses, **58** fit and **119** development cases remained eligible. Requiring publication blocks with distinct captures reduced the best source-only subsets to **40** fit cases across **three** blocks and **73** development cases across **two** blocks. In each full phase, the dependency graph connecting cases through target family, sham family or publication block had one component. The fit and development phases share zero target or sham groups. Continue with a development-only retrieval check while qualifying independent final blocks, unknowns and ambiguities. [Aggregate replay instructions](../../scripts/replay_inputs/debian_synopsis_roster/README.md)


## LD06/LD12-E039 · Check source and background independence across historical blocks

Treat two target-codename publication blocks as capture-disjoint when the effective archive captures used by their two endpoints are distinct. Exhaustive selection from the registered evaluation witness gives at most **five** such blocks. The full fit and development phases have **11** and **33** components using only shared target or sham families. Their largest components contain **548/558** and **883/928** cases. The shared prefill groups alone or the shared suffix groups alone connect each full phase. Both background links also connect all role-disjoint witnesses within their own phase. [Capture-dependence audit](../../results/general_benchmarks_evidence_loss/ld-debian-capture-independence.json)

A separate source-only protocol fixed six alternating publication blocks and required a role-family matching above **256** and at least **128** disjoint stable auxiliary families per block. The exact role matching reached **293** cases before synopsis qualification, with block counts **94, 13, 46, 137, 1, and 2**. Its integer dual matched the constructed witness. The eligible stable union had **408** auxiliary families. Checking every nonempty subset of the six blocks and constructing a uniform bank certified a maximum of **68** families per block. That failed the registered background gate. In the attained role witness, the largest block supplied **46.8%** of cases. Under equal independent block variances, case weighting on that witness yields an effective block count of **2.87**. [Six-block source receipt](../../results/general_benchmarks_evidence_loss/ld-debian-six-block-source-feasibility.json) · [Exact verification](../../scripts/audit_kam_debian_six_block_source.py)

The six target-codename pairs use twelve distinct effective captures and release dates. Sharing three alternate-codename signed envelopes connects five blocks together when dependence through that stable control is included. A result conditioned on those control archives has a different scope from transfer across independent alternate archives. This source check used existing authenticated metadata. The audit ended at source constraints before constructing evaluation episodes or scoring a model.

A separate background design allowed up to two records per family. Its total upper bound was **504** records over six disjoint banks, equivalent to at most **84** uniform records per bank. It still missed the **128-record** target. A frozen later-capture audit authenticated additional Release envelopes for **2.24 MB** without downloading package indexes. The retained and later sources together supported **five** unconditional blocks. The three compatible new pairs would require **175.49 MB** in signed deduplicated indexes. Further source qualification needs a genuinely new alternate-catalog identity and enough independent background families. [Two-record family bound](../../results/general_benchmarks_evidence_loss/ld-debian-auxiliary-alternatives.json) · [Later Release-only receipt](../../results/general_benchmarks_evidence_loss/ld-debian-later-release-only-unconditional.json)


## LD05/LD12-E040 · Test the lexical shortlist on signed development cases

Verify exact typed address and verbatim synopsis lookup before ranking. Both resolved all **749** eligible cases at both dates. For the synthetic diagnostic, omit and reorder words from each natural synopsis, with no exact phrase matches. Rank signed profiles with BM25 and character-trigram reciprocal-rank fusion. Seal ranked candidate IDs before the restricted target join. [Aggregate and provenance](../../results/general_benchmarks_evidence_loss/ld-debian-development-lexical-scout.json)

Joint recall across the two dates at depths **16, 32, 64, and 128** was **743, 747, 747, and 749** of 749. At depth 64, token and trigram Dice recovered **748/749**. Fusion's **99.73%** passed the **95%** synthetic readiness floor. It recovered every row in both witness slices (**119/119** and **73/73**). The development graph has one component, so these figures are descriptive.

The one-thread local profile used **37,375–37,456** candidates per cutoff. For the warmed two-ranker pipeline through depth 128, single-query p50 and p95 were **8.90 ms** and **11.95 ms**. Cold index build p50 and p95 were **660 ms** and **725 ms**. Authored alternatives, unknown queries, and semantic collisions require their own qualified source panels before scaling learned heads. [Replay protocol](../../scripts/replay_inputs/debian_development_lexical_scout/README.md)

The earlier Philadelphia Fed alias panel also separated ranking from acceptance. Lexical ranking placed the correct series first for **29/30** supported alias forms, while the frozen acceptance rules produced **zero** paired dated recovery across the evaluated archive addresses. Keep candidate recall and knownness endpoints separate in the next natural study. [Prior alias readout](BENCHMARKS.md#natural-revision-memory-on-an-independent-archive)


## LD05/LD12-E041 · Qualify authored alternate wording from signed descriptions

Authenticate only the first pair of Debian sid development `Translation-en` snapshots. The two objects totaled **14,919,426** compressed bytes under a **16,000,000-byte** cap. Both compressed streams and both decoded indexes matched the signed sizes and SHA-256 values. Match `Package` and `Description-md5` across the binary and translation indexes. The latter field provides the metadata join. [Debian translation index format](https://wiki.debian.org/DebianRepository/Format) · [Acquisition and selection replay](../../scripts/replay_inputs/debian_translation_en_source_feasibility/README.md)

The first development block had **193** cases, including **168** that passed synopsis qualification. All 168 joined to a single description with stable wording at both dates. **163** yielded an alternate authored sentence or paragraph after excluding the repeated synopsis, literal identifiers and near-duplicate wording. The retained cues had **6–96** normalized tokens, with median **16**. These are signed package descriptions from the same editorial workflow. The next check pairs these cues with synopsis-only candidate profiles and measures how strongly the lexical shortlist transfers. [Source-only receipt](../../results/general_benchmarks_evidence_loss/ld-debian-translation-en-source-feasibility.json)


## LD05/LD12-E042 · Measure candidate recall with authored alternate wording

Use the **163** eligible body cues and the same signed synopsis-only candidate profiles at both existing development cutoffs. Freeze ranking before joining the associated package IDs. The typed and verbatim controls recovered every case. All **326** reranked verbatim records matched the previous scout's ranks. [Paired body and synthetic scout](../../results/general_benchmarks_evidence_loss/ld-debian-development-body-lexical-scout.json) · [Sealed replay](../../scripts/replay_inputs/debian_development_body_lexical_scout/README.md)

| Both-date depth | Authored body, BM25 and trigram fusion | Authored body, Dice | Matched synthetic, both methods |
| ---: | ---: | ---: | ---: |
| 16 | 36/163 | 32/163 | 163/163 |
| 32 | 56/163 | 49/163 | 163/163 |
| 64 | 83/163 | 69/163 | 163/163 |
| 128 | 111/163 | 71/163 | 163/163 |

Depth 64 loses **49.08 points** for fusion on authored alternatives in the same cases. A reranker limited to these candidates cannot recover the **80** omitted targets. The warmed two-ranker body pipeline through depth 128 measured **11.10 ms** p50 and **16.07 ms** p95 for one query on the local CPU. This is descriptive associated-target recall in one development block. The source establishes the association to the package through the signed description join. Semantic uniqueness and unknown handling remain open. Compare frozen dense and hybrid shortlists before training a learned ranking head.


## LD08-E007 · Measure early exact fallback on a mixed workload

Use the earlier generated traces to choose an inexpensive decision after the first Rayleigh–Ritz calculation. If the fifth Ritz value is at least half the fourth, send the case to the same exact factor solver. Freeze the rule before generating **24** new cases at widths **128**, **256** and **384**. Keep the full certificate for cases that remain on the approximate branch. [Registered test and reproduction](../../scripts/replay_inputs/generated_fisher_failfast/README.md)

The precheck preserved all **six** wide-gap approvals and moved **16 of 17** exact fallbacks earlier. Across all **eight** width-384 cases it lowered paired wall time by **4.03%** and process CPU time by **4.01%** against the exact factor solver. Both estimates missed the registered **5%** adoption floor. The unchanged adaptive route was **5.11%** slower in wall time on the same mix. The separate width-256 result was **11.94%** faster in wall time, and width 128 was **7.56%** slower. All recorded approved and exact-fallback outputs matched their respective references bitwise. [Fresh timing and fidelity](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-failfast-summary.json.gz) · [Independent verification](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-failfast-verification.json)

On the earlier frozen generated model pair, the same rule would send one of KAM's two valid approximate solves to exact fallback. It would send both earlier dot fallbacks to the exact solver earlier. This retrospective decision check uses recorded Ritz values and makes no timing claim. [Frozen-model diagnostic](../../results/general_benchmarks_evidence_loss/ld-generated-fisher-failfast-model-retrospective.json)


## LD05/LD12-E043 · Compare frozen dense and hybrid retrieval on authored queries

Keep the **163** authored body cues, the two signed candidate banks, and their synopsis-only profiles fixed. Compare the earlier lexical fusion with normalized frozen Google GTR-Base cosine and fixed reciprocal-rank fusion of lexical and dense ranks. Verify the rank receipt before scoring. The local Metal run used FP32 and the pinned safetensors conversion. All three arms recovered **163/163** intact synopsis controls. [Google Research GTR](https://research.google/pubs/large-dual-encoders-are-generalizable-retrievers/) · [Frozen execution and score replay](../../scripts/replay_inputs/debian_gtr_dense_scout/README.md)

| Both-date depth | Lexical | Dense | Hybrid |
| ---: | ---: | ---: | ---: |
| 16 | 36/163 | 55/163 | 55/163 |
| 32 | 56/163 | 80/163 | 85/163 |
| 64 | 83/163 | 106/163 | 117/163 |
| 128 | 111/163 | 116/163 | 126/163 |

At depth 64, hybrid rescued **34** cases and preserved every lexical success. Dense rescued **33** and lost **10**. An unbudgeted union of the three top-128 sets recovered **129/163**, with a median **225** candidates per capture. A scorer restricted to that union still misses **34** associated targets. Deduplicating by candidate text reduced **74,753** instances to **33,968** encodings, which took **51.07 s** on the local GPU. These are descriptive results on one development block. The next comparison checks whether other signed, as-of candidate fields can improve recovery without copying the query body into the index. [Paired recall and resource measurements](../../results/general_benchmarks_evidence_loss/ld-debian-gtr-dense-scout.json) · [Unbudgeted candidate ceiling](../../results/general_benchmarks_evidence_loss/ld-debian-gtr-candidate-union.json)

![Both-date candidate recall at depths 16 through 128 for lexical, dense, and hybrid retrieval from synopsis-only profiles](figures/debian-authored-recall.png)


## LD05/LD12-E044 · Add signed as-of candidate metadata to the frozen shortlist

Use the same **163** authored queries and the same candidate IDs at both dates. Add signed package name, source name, section, and unversioned `Provides` to each candidate synopsis. Omit the long descriptions, version values, and researcher-defined family IDs. Keep the lexical and GTR ranking functions, tie order and budgets fixed, and score after sealing ranks. [Paired metadata verification](../../results/general_benchmarks_evidence_loss/ld-debian-gtr-asof-metadata.json)

At depth 64, lexical both-date recall moved from **83** to **88**, dense from **106** to **119**, and hybrid from **117** to **126** out of 163. Hybrid rescued **11** and lost **two**, for a **5.52-point** gain. At depth 128 it recovered **132/163**, or **80.98%**. All verbatim controls passed and the synopsis-only ranks reproduced exactly.

The extended profiles raised cold candidate tokenization and encoding from **51.05 s** to **155.02 s**. Warm hybrid medians changed by about **0–1.2%** for one query and **0–2.4%** for batch 64 across the two dates. The change measures candidate fields with fixed retrieval methods. Repeat the same comparison on separate development captures and source families before selecting these fields for a final experiment. [Replay and state scope](../../scripts/replay_inputs/debian_metadata_augmented_scout/README.md)

## LD05/LD12-E045 · Qualify source-defined ambiguity and absence separately

Use signed development catalogs to identify stable duplicate normalized synopses, bare-query `Provides` membership collisions, and addresses in a signed alternate catalog that are absent from the target catalog. The strict revised lanes contained **53** duplicate-synopsis cue-block rows, **43** `Provides` collision rows and **984** alternate-address absence rows. Cases share source families and time blocks.

Across any two capture-disjoint development blocks, the family-count ceilings are **21** duplicate-synopsis and **11** `Provides` collision cases. Both miss the **24-per-class** gate. Associated address absence can meet it and measures coverage of the exact scoped catalog. Semantic uncertainty remains a separate task. A version-free single-catalog membership contrast can test structural collisions at lower source cost. [Typed ambiguity and absence audit](../../results/general_benchmarks_evidence_loss/ld-debian-ambiguity-absence-development-summary.json) · [Independent replay](../../scripts/replay_inputs/debian_ambiguity_absence/README.md)

## LD06/LD12-E046 · Authenticate a distinct alternate codename and preserve the record format

At the cached April 3 and April 10, 2026 Sid endpoints, both Bookworm Release envelopes authenticated to the same signed contents dated January 10, 2026. The two signed index identities were unchanged within the pair and shared no digest with the five retained Trixie controls. The incremental signed index size is **18,287,080 bytes**, with the Sid endpoints already cached. This was a Release-metadata preflight. Stable exact control Versions, independent role families and auxiliary-bank size require the separate source check. [Signed preflight receipt](../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-release-preflight.json) · [Signature verification](../../scripts/replay_inputs/debian_bookworm_release/README.md)

One existing tag byte can represent Bookworm while preserving the Sid and Trixie tags. Lean checks round-trip, injectivity, vacancy separation and old frame preservation. The generated storage replay matched **516** original byte encodings, restored **126** values from an original snapshot and isolated a Bookworm Put and Delete from both legacy codenames. Retained storage stays at **29,737 bytes** for 131 slots. The fixed shared schema grows from **30 to 39 bytes**. [Tag extension proof](BookwormTagExtension.lean) · [Generated codec check](../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-codec-smoke.json)


## LD06/LD12-E047 · Check the Bookworm block before the full source expansion

Stream the two authenticated Bookworm indexes and independently verify the four cached Sid projections. The new payloads used **18,290,453** bytes including HTTP metadata, below the **19 MB** cap. Reserve all fit and development families and the existing O01/O07 roles. For the new O05 block, require a literally unchanged alternate control Version, at least **43** distinct role pairs and **128** stable background families. [Frozen plan and replay](../../scripts/replay_inputs/debian_bookworm_o05_source/README.md)

The exact role-disjoint capacity was **232** cases across **464** families. The allowable stable background inventory contained **878** families after exclusions. Both early source gates passed. Adding Bookworm metadata coalesced the previously retained O01/O07 role families from **462** to **460**. The six-block qualification must therefore reselect the older roles under the new common coalescer and verify the joint background allocation. The early audit used source metadata only. [Source-only receipt](../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-o05-source.json)

## LD09-E002 · Separate forgetting from read routes and stored values

Use six fresh paired generated codebook tasks with the repository's ExactTopKRouter and VectorExperts. Match old and new exposure, and retain the same old optimizer state before the new task. Cross the old and final router with the old and final values to separate the effect of the two changes at the old-task endpoint. [Frozen protocol and independent replay](../../scripts/replay_inputs/generated_expert_retention/README.md)

Old-task NLL rose by **7.237 nats** with native top-four routing. The symmetric route attribution was **3.628 nats** and the value attribution was **3.610 nats**. Their difference **−0.018 nats [−0.078, +0.045]** missed the registered dominance gate. The two-factor interaction was **+6.180 nats**. Restoring the old support IDs while retaining the final score weights and values removed **5.674 nats** of excess along that specified replacement path. The separately fitted all-experts soft read forgot **5.597 nats**, or **1.640 nats** less than native with paired interval **[−1.890, −1.405]** for full minus native. [Paired outcomes](../../results/general_benchmarks_evidence_loss/ld-generated-expert-retention-summary.json.gz) · [Exact replay check](../../results/general_benchmarks_evidence_loss/ld-generated-expert-retention-replay-verification.json)

The fixed-support positive control cloned the old rows to isolate writes. Its old logits stayed bitwise identical over **576** new-task updates, with the same new logits, gradients, active values and optimizer moments as the shared-row comparison. Reusing the old rows raised old loss by **1.988 nats**. The protection relies on unchanged realized values and fixed read IDs and weights. Zero current gradient alone allows AdamW's prior state to move a row. The clone establishes locality and motivates a matched-capacity comparison. [Read-locality and endpoint decomposition proof](../../scripts/replay_inputs/generated_expert_retention/ExpertReadLocality.lean) · [Compiler and axiom audit](../../results/general_benchmarks_evidence_loss/ld-generated-expert-retention-lean-audit.txt)


## LD05/LD12-E048 · Replicate metadata fields on a separate development pair

Use the signed November 29 and December 6, 2025 captures, with endpoints distinct from the first scout. Apply the same published-description selection and the same candidate profiles, GTR revision, lexical scoring and ranking budgets. Exclude every target or sham family from the **193** cases registered for the first block. The resulting **190** authored cases include **36** strict role witnesses. [Sealed replication and replay](../../scripts/replay_inputs/debian_metadata_late_replication/README.md)

The initial preparation stopped before ranking on a duplicate-stanza check. Independent source parsing found **13** and **17** repeats in the two catalogs. All repeated rows had identical normalized synopses and identical allowed metadata fields. First and last selection produced the same frozen projections. A new source lock merged those identical entries while preserving the opaque IDs and the original failure receipt.

At depth 64, hybrid both-date recall rose from **127/190** to **136/190**, with **14** rescues and **five** losses. The strict witness subset improved from **25/36** to **28/36**. Dense rose from **126/190** to **137/190**, and lexical from **101/190** to **106/190**. All verbatim cases passed. At depth 128, augmented hybrid recovered **143/190** (**75.3%**), below the **95%** candidate target.

Cold encoding increased from **52.19 s** to **206.49 s**. Warm batch-64 hybrid median time changed by about **0.2–1.3%** across captures. The gain repeated on a separate development block with the same signed wording source, and the cold cost repeated as well. The study estimates associated-target recall in one additional block. [Replication measurements](../../results/general_benchmarks_evidence_loss/ld-debian-gtr-late-metadata-replication.json)


## LD06/LD12-E049 · Qualify six independent source blocks jointly

Lock O01, O05 with Bookworm, O07, P1, P2 and R2 before acquiring 16 additional signed indexes. The blocks use 12 distinct Sid captures and publication dates plus disjoint alternate control envelopes and indexes. Hold each alternate control's selected exact Version constant. Count each coalesced source family once across target, sham and background roles in all blocks. The 16 new objects and their response headers used **175.01 MB** within the **178 MB** cap. All 36 cached or new signed index objects were rehashed before qualification. [Frozen source plan and aggregate verification](../../scripts/replay_inputs/debian_six_joint_source/README.md)

The gate of **43 role pairs and 128 stable background families per block** passed. An independent allocation also achieved the exact balanced maximum of **128 role pairs and 128 background families per block**, or **768 role pairs** across the six blocks, with **2,304 globally distinct** families supporting the witness. Among **262,143** Hall subsets, the two P1 role slots bound the common maximum at half of 256 available families. At fixed background size the uneven aggregate has upper bound **1,028** role pairs. The audit did not optimize the uneven allocation. [Source qualification, Hall certificate and assignment commitments](../../results/general_benchmarks_evidence_loss/ld-debian-six-joint-source-qualification.json)

The wider family join protected **9,266** known fit and development groups from evaluation assignment. It also identified **five** fit–development overlaps across complete observation families. None was a direct role in both phases. If the old fit roster is retained for new tuning, drop all **150** touched development episodes and reseal the remaining **778** across four blocks. The earlier fixed-scope results retain their original estimands. [Family rejoin and count-only impact](../../scripts/replay_inputs/debian_six_joint_source/README.md)

A generated wire-format check reproduced **160** full five-view replays with both same-name alternate codenames represented at fixed input and store sizes. The natural qualification used signed source metadata only. Query wording, candidate coverage, class eligibility and learned outcomes require separate gates. The six blocks are the units of source replication. [Generated typed-wire check](../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-five-view-wire-smoke.json)

## LD09-E003 · Freeze optimizer state at matched expert capacity

Compare five generated arms, each with 32 key rows, 32 value rows and the same two-coordinate cue. Fit a shared cue-only assignment on separate calibration data. The two reserved halves start with their own random rows and each uses 16 of the 32 rows during its phase. Compare exact freeze and masking on old values after the task switch, with an additional no-old-decay sensitivity. The old keys and their state remain fixed in the reserved arms. Include reserved full-width and open full-width reads. [Frozen protocol, outcomes, and exact replay](../../scripts/replay_inputs/generated_reserved_expert_capacity/README.md)

Across six seeds, exact protection preserved old values and saved AdamW state bitwise and reproduced the mask arms' **768** new-task updates. The old parameter steps stayed at **192** under exact freeze and advanced to **320** under a zero-gradient mask. With old weight decay, the mask increased old NLL by **0.02423 nats [0.02274, 0.02594]**. Without old decay, old values still moved about **2.1%** in relative L2 and the NLL effect reversed to **−0.00150 [−0.00164, −0.00137]**. The reserved full-width read also preserved old NLL exactly. The open full-width reader increased old NLL by **0.02479 [0.02217, 0.02756]** with the same exposure and number of stored parameters.

The selector recovered all owners on the held-out opposite-sign layout and **98.14% [94.43, 100.00]** on near-cancellation cues. Under the latter stress, the exact reserved arms retained **97.97%** old answer accuracy and the open full arm **2.88%**. This generated comparison identifies the effect of update isolation under a supplied ownership cue. A separate natural experiment must establish whether suitable ownership information is visible at inference. [Paired outcomes and state checks](../../results/general_benchmarks_evidence_loss/ld-generated-reserved-expert-capacity-summary.json.gz)


## LD05/LD13-E050 · Check whether less GPU padding preserves exact rankings

The frozen FP32 GTR pipeline sorts profiles by word count before building candidate embeddings. Tokenizer-length sorting keeps **1,106,545** useful positions and reduces allocated positions from **1,879,576** to **1,113,480** across **37,256** profiles. Candidate build time on Apple Metal dropped from **236.84 to 123.15 seconds** in the first cold pair. The timed region includes tokenization, sort, padding and network execution. [CPU allocation audit and Metal timing protocol](../../scripts/replay_inputs/debian_gtr_token_bucketing/README.md)

Every one of the **652** frozen development requests preserved its top-128 membership under each scorer. The dense and hybrid scorers each changed ordering on **two** requests. The largest embedding-element difference was **2.42 × 10⁻⁷**. The exact-order gate therefore stopped the run before reversed-order timing and rejected adoption. This is cache-build timing on one GPU. It leaves exact incremental reuse under the original numeric shapes as an independent test. [Opaque-input rank comparison](../../results/general_benchmarks_evidence_loss/ld-debian-gtr-token-bucketing-metal.json)


## LD05/LD12-E051 · Bound what the shared cue and candidate union can recover

Retain all six archived corpus rankings, crossing synopsis and metadata profiles with lexical, dense and hybrid scores. The top-64-per-list union recovered **131/163** and **143/190** across both dates, at median widths **147** and **155**. At top 128 per list, the union recovered **138/163** and **151/190**, at median widths **293** and **300**. No reranker of those unions can recover the remaining **25** and **39** associated targets. The six-list union at 128 adds just **one** discovery and **three** later cases to the metadata-only union. [Exact archived-rank retrospective](../../scripts/replay_inputs/debian_metadata_cross_block_retrospective/README.md)

Within each panel every target identity is distinct, but the normalized cue has only **70** distinct values among **163** discovery cases and **144** among **190** later cases. A deterministic singleton reader with that cue and a fixed shared candidate bank at each cutoff can correctly assign at most **70/163** and **144/190** associated identities. Lean proves the bounds, their unrestricted panel-oracle sharpness and the exact finite-list generalization. This concerns the observation provided to a reader. Additional episode state or candidate membership can distinguish cases that share the normalized cue. [Six Lean theorems and scope](../../scripts/replay_inputs/normalized_cue_collision_ceiling/README.md)

## LD05/LD12-E052 · Restrict addressing to the entries visible in the writer store

Freeze each episode's signed Sid addresses from its common writer prefill and suffix. Use the same candidate membership in the paired views, with median store widths of **127** and **124**. At depth one, metadata raised BM25 and trigram fusion from **78 to 83 of 163** discovery pairs and **102 to 109 of 190** late pairs. At depth 64, augmented recall reached **158/163** and **181/190**, covering about half of the typical store. Exact typed and verbatim recovered every pair. [Frozen lexical protocol, paired metrics and timings](../../scripts/replay_inputs/debian_store_local_address_scout/README.md)

The writer fixture includes designated role records. The result estimates lexical associated-address recall given that candidate set. Candidate construction can itself expose information about the target, and the score does not measure revision handling or value accuracy. The next check evaluates what membership reveals on cue-matched and symmetrized development episodes. [Independent aggregate verification](../../results/general_benchmarks_evidence_loss/ld-debian-store-local-address-scout.json)


## LD05/LD12-E053 · Isolate the signal in store membership

The two normalized cue counts grew from **70 to 163** and **144 to 190** when the input included the actual store membership. A cue-free inverse-membership-frequency ranker recovered the intended address at rank one on both dates in **83/163** and **97/190** cases. It also recovered the sham address in **73/163** and **89/190**. At rank four it retained both opposing addresses in **150/163** and **185/190**. Rare role insertion explains an important part of the initial store-local result. Keep the candidate membership and row order fixed while changing which address the cue requests. [Verified membership diagnostic](../../scripts/replay_inputs/debian_store_membership_diagnostic/README.md)

## LD05/LD12-E054 · Change the requested address while holding the store fixed

Qualify authored wording for both role addresses. Require identical visible candidates and row order for the opposing cues and matched role frequencies at both cutoffs using the other development block. The resulting panels contained **81** early and **80** late pairs, plus **20** signed unchanged controls per panel. Score a pair only when both cues choose their own addresses at rank one on both dates. [Frozen paired rerender](../../scripts/replay_inputs/debian_store_balanced_role_rerender/README.md)

Synopses scored **18/81** and **29/80**. Signed candidate metadata raised this to **21/81** and **35/80**. Cue-invariant controls scored exactly zero. Exact typed lookup passed every opposing pair and all 40 unchanged controls. At rank four, cue-free rarity could still retain both role addresses, scoring **48/81** and **77/80** versus metadata lexical's **46/81** and **46/80**. The result shows source-associated resolution at rank one under the controlled shared store. Semantic uniqueness and native revision accuracy remain separate questions. [Independent aggregate](../../results/general_benchmarks_evidence_loss/ld-debian-store-balanced-role-rerender.json)

## LD12/LD13-E055 · Estimate the resolution available from six source blocks

Simulate paired readings at 43 and 128 cases per block under independent source blocks and varying within-block correlations. For a hypothetical **10-point** gain, **40%** paired discordance and **0.01** within-block correlation, both a positive 95% t lower endpoint and the exact block sign-flip confirmed in **22.38%** and **44.55%**, respectively. At 128 cases, the same probability was **77.82%** at correlation zero and **23.10%** at correlation 0.03. No evaluation data enter this sensitivity. [Full simulation grid](../../scripts/replay_inputs/debian_six_block_power/README.md)

With six blocks, a two-sided 5% exact sign flip requires all six to be favorable. In the stated model with correlation 0.01, its directional limit is **71.25%** even with arbitrarily many cases per block. Additional independent sources and measured development discordance matter more than a nominal count of 768 individual records. The simulation leaves fit-seed variation and common archive shocks outside its scope.

![Two simulated six-block sample sizes and the analytic limit for a sign check alone as within-block dependence rises.](figures/debian-six-block-power.png)

## LD06/LD12-E056 · Qualify ambiguity and absence under observable membership changes

Screen the four historical development capture pairs after excluding all **4,526** expanded known fit observation families. Under time-varying membership, singleton-to-two duplicate wording has an exact source-family ceiling of **one**, or **zero** if the role-address inventory stays fixed. Literal alternate names from Provides yield **zero**. Exact typed natural presence-to-absence qualifies **116** independent families across four blocks, up to **68** across a disjoint pair, and passes the **12+12** per-pair control requirement. [Separate counts and exact verification](../../scripts/replay_inputs/debian_development_observed_controls/README.md)

In a separate single-publication scope, the conservative distinct-family ceilings are **57** for duplicate wording and **21** for literal alternate names. The all-class witness attained **24** on each other lane and **21** on literal ambiguity. Neither scope clears the full temporal ambiguity gate. These are authenticated catalog membership labels and make no claim about semantic unknown queries.

## LD09-E004 · Check unused source papers for a natural ownership test

A metadata-only roster census finds at most **27** unused QASPER papers under the prior full-width edit rule, or **42** with crops. The proposed controlled study needs **56** independent papers with two verified irrelevant donors each. This is an upper bound before donor review and further exclusions. Keep the fixed-capacity generated retention result at its controlled scope. A natural test requires a newly qualified edit rule or an independent evidence dataset. [Count-only audit and replay](../../scripts/replay_inputs/qasper_selector_source_capacity/README.md)


## LD09-E005 · Qualify a distinct natural source with annotated evidence spans

The publisher's training archive contains **423** ContractNLI documents and the family audit retained **414** groups. Each contract carries fixed hypotheses with publisher entailment, contradiction, absent-mention and evidence annotations. Require a single unique witness and two disjoint equal-token donors with the same width and at least 32 tokens of distance from the witness. Equal-token windows outside every published witness supplied **358** groups. Requiring both donors to be whole spans of exactly the requested width yielded only **34**. [Publisher specification](https://stanfordnlp.github.io/contract-nli/) · [Training-only source replay](../../scripts/replay_inputs/contractnli_store_source/README.md)

A locked follow-up lets each full donor span include up to eight of its original neighboring tokens while preserving prompt width. This yielded **292** groups, including **270** entailment-eligible and **128** contradiction-eligible groups, with an exact balanced ceiling of **128 per label**. Even a two-token extension gave **50** per label. The data source clears geometric qualification. Both donor irrelevance and witness sufficiency require blinded review before any score is interpreted. The publisher development and test members remain unopened. [Bounded donor source results](../../results/general_benchmarks_evidence_loss/ld-contractnli-complete-donor-source.json)

## LD10-E005 · Certify a fixed expert read and its route cell during optimization

For a scalar expert read with fixed coefficient vector \(a\), target \(y\) and plain constant-step gradient descent on squared error, the residual advances as \(r_{t+1}=(1-\eta\|a\|^2)r_t\). Lean derives the exact path and proves convergence for \(0<\eta\|a\|^2<2\). In the nonoscillating range \(0\leq\eta\|a\|^2\leq1\), the path coordinate is monotone and the total travelled length is explicit. For affine scores, positive selected-versus-omitted gaps at steps zero and \(N\) then certify the selected set at every intermediate step, provided the routed branch implements the stipulated update. [Eleven scoped Lean theorems and compiler audit](../../scripts/replay_inputs/fixed_read_least_squares/README.md)

The checked oscillating example has positive endpoint gaps at steps zero and two and crosses the route boundary at step one despite strict residual contraction. The result concerns one repeated target and fixed read weights in real arithmetic. Changing examples, AdamW, and changing normalized scores need new arguments.


## LD05/LD13-E057 · Reuse embeddings with the original Metal batch shapes

Use the signed earlier candidate bank as a prior cache. Reuse a row only when its complete input text digest, reference padded width, batch size and pinned numeric environment match. Repack missing rows with the same reference shape and restore the exact row order. The timed reuse path verifies and reads the prior cache, tokenizes the current input, runs new encodings and assembles the current cache. [Frozen protocol and generated same-shape fixture](../../scripts/replay_inputs/debian_gtr_exact_incremental_cache/README.md)

Two paired orders reduced build time from **205.17 to 143.80 s** and **292.15 to 161.43 s**, saving **29.91%** and **44.74%**. Both preserved all **37,443** FP32 vectors bitwise and every ordered top-128 row on all **760** dense and hybrid requests. Reuse substituted **22,329** vectors and still encoded **15,114**. The cache occupied **114.45 MB** and seeded once in **193.16 s** plus **1.72 s** for verification and writing. This passes the candidate-update gate on one Metal device. Query latency and fresh cache construction have separate cost scopes. [Two paired timing and fidelity receipts](../../results/general_benchmarks_evidence_loss/ld-debian-gtr-exact-incremental-metal.json)

## LD06/LD12-E058 · Check independent registry sources for temporal alias collisions

Across 32 pinned MDN BCD development releases, **189** explicitly named alias scopes changed. Applying publisher-declared prefixes raised the count to **209**. Zero changed scopes had multiple independent owners, before applying browser-version and source-history restrictions. The observed author-maintained alias lane therefore lacks the required natural ambiguity cases. [Exact MDN source-only receipt](../../results/general_benchmarks_evidence_loss/ld-bcd-development-alias-source.json)

GLEIF declares typed trading names under stable entity IDs and offers dated Golden Copy documents. Four fixed publisher metadata responses confirm archive identities and advertise **4.019 GB** for four full XML inventories, or **2.077 GB** for an anchored full-plus-delta replay. These estimates omit relationship records and issuer corroboration. Record bytes, candidate yield and independent source provenance remain unverified. [Prospective alias design and metadata preflight](../../scripts/replay_inputs/gleif_typed_alias_prospective/README.md)


## LD10-E006 · Check the affine route certificate against direct routed updates

On **504** generated cells, compare the closed form with explicit fixed-branch and routed updates. Check the residual, parameters, affine gap, path length, and first support change. All **288** nonoscillating cells agreed with the strict two-endpoint test. In **106** the support stayed fixed and in **182** it changed. Among **216** oscillating cells, **70** actually retained the initial support while the nonoscillating certificate's assumptions excluded them. A direct two-endpoint rule would falsely certify **75**. The largest scaled discrepancy between the analytic and iterative paths was **8.11 × 10⁻¹⁵**. [Frozen generated cases and exact replay](../../scripts/replay_inputs/fixed_read_route_numeric/README.md)

The generated controls distinguish residual convergence from support stability. One chosen alternate branch crosses and returns before converging to the original target. The tie control retains one selection under its exact index priority even when strict separation fails. These are checks of scoped mathematical predictions. They do not estimate how often trained KAM layers remain in one route cell. [Aggregate and independent verification](../../results/general_benchmarks_evidence_loss/ld-fixed-read-route-numeric-summary.json.gz)


## LD05/LD12-E059 · Compare frozen dense and lexical scoring on identical opposing stores

Use the same frozen 81 and 80 paired development stores, lexical and cue-invariant controls, and 40 unchanged direct cases. Embed only the signed candidate profiles and the opaque authored queries with the pinned GTR-Base. The primary outcome requires both opposing addresses at rank one at both dates. Seal the ranks before scoring. [Exact replay and scoring scopes](../../scripts/replay_inputs/debian_balanced_store_dense_scout/README.md)

In the discovery block, lexical scored **21/81**, dense **58/81**, and hybrid **42/81**. In the distinct later block they scored **35/80**, **51/80**, and **39/80**. The dense gain over lexical dropped from **45.68** to **20.00 points**, with **38** rescues and **one** loss early, and **22** rescues and **six** losses later. Both panels kept cue-invariant baselines at zero on the strict metric and passed all exact typed controls. Dense unchanged direct controls reached **17/20** and **14/20**. [Paired outcomes, readback and timing](../../results/general_benchmarks_evidence_loss/ld-debian-balanced-store-dense-scout.json)

The local GPU encoded **4,405** unique candidate texts in **25.04 s**. Across cutoff bands, warm p50 ranged **0.25–0.50 ms** for lexical, **15.5–35.9 ms** for dense, and **14.1–17.3 ms** for hybrid. This development result concerns source-associated identities. The next comparison tests whether inexpensive inference-visible confidence can reduce dense calls while preserving the stricter paired outcome.

## LD05/LD13-E060 · Use a partial rank that preserves exact cutoff ties

Partition once to get the kth score, take every higher row, fill any remaining capacity with the earliest tied rows, and stably order only the result. Exact ordered outputs matched stable full sorting on all **1,494** generated checks. Naive partition followed by sorting only its selected rows disagreed on **373**. The checks span empty and full requests, concentrated ties, standard dense scores and populations up to 100,000. [Generated tie and timing fixture](../../results/general_benchmarks_evidence_loss/ld-exact-partial-corpus-rank-generated.json) Lean proves that a valid cutoff and ordinal tie fill construct the unique stable top set, whose stable order equals the full-sort prefix. [Stable cutoff construction and compiler audit](../../scripts/replay_inputs/stable_cutoff_selection/README.md)

With actual signed development candidate inventories and the same CPU dot scores and base rankings, both dense and hybrid returned exactly the same ordered top 128 on all **652** requests. Final dense selection saved **88.6–89.1%**, and final hybrid given both base ranks saved **84.7–86.4%**. The complete hybrid ranking after query encoding saved **20.1%** and **18.5%** across the two cutoffs, including lexical scoring, dot products and base sorting. Query encoding and serving overhead are distinct. [Frozen parity and paired timings](../../scripts/replay_inputs/debian_exact_partial_rank/README.md)

## LD09-E006 · Check isolated legal evidence and donors under blinded review

On the publisher training member, select **eight** disjoint families with entailment and contradiction matched on four hypotheses and fixed token-width bands. Give two separately tasked assistant reviewers the same 24 excerpts in independent blinded orders. Each family has one source witness and two equal-length donors. Use a fixed relevance rubric and match the votes only after both are sealed. [Frozen local screen](../../scripts/replay_inputs/contractnli_blind_local_pilot/README.md)

Both reviewers recovered the publisher direction for **3/8** witnesses and deemed **7/16** donors irrelevant. One family passed both donor checks, and **0/8** passed all three checks together. Tag agreement was **19/24**. This small isolated-excerpt study shows that source geometry alone leaves witness sufficiency and donor irrelevance unresolved. The reviewers share an assistant model family, and neither human experts nor contextual review entered these results. The publisher development and test members remain unopened. [Count-only outcome](../../results/general_benchmarks_evidence_loss/ld-contractnli-blind-semantic-local-pilot.json)


## LD10-E007 · Certify all affine margins from the first oscillating step

For the fixed least-squares read with residual factor \(q=1-\eta\lVert a
Vert^2\) in \([-1,0]\), all powers \(q^t\) lie between \(q\) and one. Both ends occur at steps one and zero, respectively. The fixed path therefore stays within the segment reached by its first step. Lean proves that every affine selected-versus-omitted margin is strict at all times exactly when the initial and first-step margins are strict. When the selected branch implements the fixed update, the realized routed trajectory follows that certificate at every step. [Six warning-as-error Lean theorems and audit](../../scripts/replay_inputs/fixed_read_signed_step/README.md)

The certificate includes \(q=-1\), which can keep the selected set fixed under a noncontracting residual. Strict convergence holds only in the open contraction interval. The result covers one scalar objective repeated with fixed read weights, affine scores and plain gradient descent.

## LD09-E007 · Check how many ContractNLI donors survive a conservative qualifier screen

Exclude all eight previous pilot families. Veto literal markers for source definitions, scope, qualifications, exceptions and cross-references. The rule flagged **329/1,334** donor excerpts in **269/667** otherwise eligible rows. Matching both original donor padding counts retains **413** rows, including **398** unchanged and **15** replacements. Only **three** replacement rows carry contradiction, below the planned four before family deduplication. [Count-only qualification and exact replay](../../scripts/replay_inputs/contractnli_donor_screen_census/README.md)

Allowing any original borrowed context up to eight tokens retains **555** rows in a separate sensitivity. The different padding can affect the comparison. The literal screen provides an exclusion rule. Detecting semantic irrelevance and qualifying witnesses still require independent review of the actual assembled inputs.


## LD05/LD13-E061 · Rerank only when lexical matchers disagree

Select a cheap inference rule using the discovery block alone. At the 50% budget, the selected rule calls GTR only when the BM25 and trigram winners disagree. It used **140/324** dense calls and solved **48/81** strict pairs early. On the later block, the lock used **102/320** dense calls, or **31.9%**, and solved **45/80**, versus lexical **35/80** and all-GTR **51/80**. The **−7.5-point** dense comparison missed the five-point retention margin. The conditional paired interval was **[−11.1, 0.0]**. [Locked criteria, exact replay and full budget frontier](../../scripts/replay_inputs/debian_balanced_lexical_gtr_cascade/README.md)

One of the 21 reference dependence groups contained **46** of the 80 pairs. Leaving it out reduced the GTR deficit to **5.9 points** and the gain over lexical to **2.9 points**. Median component timings from the earlier device run give a **6.31 vs 18.30 ms** cascade versus dense proxy. No fresh end-to-end serving latency entered that estimate. A label-aware oracle could solve **58/80** using the two archived prediction streams at the call cap. Its labels are unavailable at inference. [Sensitivity and resource calculation](../../results/general_benchmarks_evidence_loss/ld-debian-balanced-lexical-gtr-cascade-component-sensitivity.json)

## LD06/LD12-E062 · Qualify dated Wikipedia disambiguation revisions by metadata

Freeze 12 unique main-namespace disambiguation pages and alternate six into each of two disjoint date ranges. Request only the last source revision ID, timestamp, size and hash at each cutoff. All **24** small requests completed. The 2020–2022 range produced **6/6** complete pairs and **five** byte changes. The 2023–2025 range produced **4/6** complete pairs and **two** byte changes. The latter missed the required **five** complete pairs. Source changes do not establish link-membership changes. No article content was requested. [Registered limit, verified metadata and follow-up design](../../scripts/replay_inputs/wikimedia_disambiguation_metadata/README.md)

## LD09-E008 · Check context expansion on the original blinded pilot families

Try equal exact additions of 16 and eight original neighboring tokens within each witness and both donors in the eight original training families. The source screen preserves character boundaries, independent tokenized widths and donor separation from every annotated witness. Each dose passed **7/8** families and **three** complete entailment–contradiction hypothesis pairs. An expanded donor from the excluded contradiction family overlapped at least one publisher evidence span under every allowed split. [Frozen geometry screen and aggregate](../../scripts/replay_inputs/contractnli_matched_context_census/README.md)

At each dose, **three of seven** eligible witnesses also touch a second annotated span. That can change what evidence the witness supplies. The follow-up stopped at geometry. A fresh roster that jointly qualifies all roles before blind review can test whether common context improves witness sufficiency. The original blinded estimates remain tied to the isolated excerpt format.


## LD05/LD13-E063 · Choose full or partial ranking by workload size

In generated timing calibration, select partial ranking at candidate counts of at least **512** and selected fractions of at most **one half**. A fresh data seed matched all **2,292** ordered outputs. The geometric mean wall ratio on fine and quantized scores was **0.437** against full sorting, and the worst narrow-store 127-entry ratio was **1.013**. A separate all-equal stress case reached **3.746×** the full-sort time. [Frozen dispatch replay](../../scripts/replay_inputs/rank_dispatch_crossover/README.md)

Checking three score positions followed by an exact all-equal reduction preserved ordering, but the first reduction missed the stress timing limit. A new independent run used an exact zero count of unequal scores before returning the earliest ordinal prefix. It matched all **1,026** ordered checks including adversarial probe coincidences, reduced the observed worst all-tie time to **0.771×** the full-sort reference, and cost **1.6%** on the typical partial-path geometric mean. This is CPU operator timing on a fixed generated size and score grid. [Confirmed all-tie repair](../../results/general_benchmarks_evidence_loss/ld-stable-rank-all-tie-guard.json)


## LD05/LD10-E064 · Identify the early learning signal on a known binding task

Use generated quartets containing all four combinations of two sign factors plus ten shared nuisance coordinates. The label is their product. Hold out independent nuisance groups and match 104 trainable coordinates, minibatches and 96 updates across the SiLU head initializations. In a target-minus-neutral BCE comparison at the same outputs, the initial input-weight gradient scaled with exponent **1.000** and the initial readout gradient with exponent **2.000** at small hidden initialization scales. Both prespecified ranges passed in all six seeds. [Frozen gradient probes and matched learning curves](../../scripts/replay_inputs/generated_silu_binding_signal/README.md) Lean proves exact directional stationarity at zero inward weights for the complete sign quartets and arbitrary starting readout. [SiLU and logistic loss proof](../../scripts/replay_inputs/balanced_binding_initialization_lean/README.md)

The stock AdamW zero-start runs generated first-step gradients of **4.35 × 10⁻¹⁹ to 1.47 × 10⁻¹⁸** under floating-point reduction and ultimately recovered **383/384** shifted quartets. A matched implementation that sums each full quartet first canceled the gradient exactly. All six of those starts remained at zero and recovered **0/384**. The same implementation resumed learning after a deliberate nonzero perturbation, and matched stock nonzero-case gradients within **1.13 × 10⁻¹⁷**. [Matched accumulation replay](../../results/general_benchmarks_evidence_loss/ld-generated-silu-zero-symmetry.json.gz)

With every outward coefficient starting at zero, the first label-oriented training gain scaled as the fourth power under SGD and under AdamW below its epsilon transition. In the tested intermediate band the AdamW slope was **2.111**. At scale **0.01**, random-direction heads resolved **0/384** whole held-out quartets after one step, while the four-view interaction projection had the right sign on **384/384**. Paired rows aligned with the known factors resolved **384/384** without projection. The result applies to known generated factor coordinates and a fixed two-choice margin. The prior learned natural-encoder comparison still requires diagnosis at its own input representation. [Same-function first-step replay](../../results/general_benchmarks_evidence_loss/ld-generated-silu-zero-readout.json.gz) · [Prior magnitude transfer](SILU_MAGNITUDE_TRANSFER.md)

![First-step signed training gain versus hidden initialization scale for two optimizers starting at zero readout.](figures/silu-first-step-binding-gradient.png)

## LD05/LD13-E065 · Reuse exact queries across repeated cutoff requests

On the frozen chronological balanced-store replay, use the same batch-one encoder and candidate embeddings. Cache the exact text embedding for up to 256 queries with a fixed least-recently-used policy. **509 of 724** requests hit. Across three independently reset paired runs, total synchronized time went from **11.81–13.06 s** to **3.53–3.86 s**, a median **70.5%** saving. All query vectors, both score arrays and complete dense and hybrid orderings matched bitwise or exactly. [Registered replay, hit and miss timings](../../scripts/replay_inputs/debian_balanced_query_embedding_lru/README.md)

Hits took **0.395–0.418 ms** median, and misses **14.57–15.50 ms**. Repeated wording is a design feature of paired dated requests. Actual serving gains depend on workload recurrence and any additional cache invalidation. [Verified aggregate](../../results/general_benchmarks_evidence_loss/ld-debian-balanced-query-embedding-lru.json)

## LD06/LD12-E066 · Verify source age before freezing the next Wikipedia slice

Use a new disjoint category slice and check existence before 2020 before freezing the 12 stable page groups. The first **17** age checks yielded those 12 groups. Both chronological ranges supplied **6/6** complete metadata pairs, with **three** early and **five** later visible source-byte changes. **42** official calls used metadata only. The earlier unscreened negative retains its original scope. Source age qualification permits a small archived-content audit of literal membership. [Freeze and source-only verification](../../scripts/replay_inputs/wikimedia_disambiguation_age_prefilter/README.md)


## LD05/LD10-E067 · Separate real gradients from mean-reduction roundoff

Check the same analytically stationary starting state over seven batch widths, both FP32 and FP64, and two permutations of complete quartets. A separate fresh sample expands the non-power-of-two widths. Explicitly accumulating the four contributions first kept exact zero on all **432** cases. Stock gradient left residuals on **288** non-power-of-two cases, while all **144** tested power-of-two cases stayed at zero. The largest observed residual was **1.59 × 10⁻⁹** in FP32 and **3.42 × 10⁻¹⁸** in FP64. [Locked width, precision and order studies](../../scripts/replay_inputs/silu_rounding_layout/README.md)

In a separate **96**-case comparison, normalize the loss before backward or divide the fully summed gradient by the same number afterward. Both have the same real derivative. Normalization inside stock backward left nonzero residuals in **48** cases. Dividing after summation preserved exact zero in all **96**. This scope identifies an accumulation effect on the tested CPU implementation and fixture. [Matched normalization timing](../../results/general_benchmarks_evidence_loss/ld-generated-silu-mean-placement.json)

## LD05/LD11-E068 · Break the batch symmetry while keeping the epoch fixed

At exactly zero inward weights with the same nonzero readout, compare batches of complete quartets with individually shuffled views. Match all **192** views per epoch, **48** views per step, the optimizer's fixed rate and **96** updates. Two shuffle rules either preserve exactly 24 positive and 24 negative views at every step or leave the within-batch class count unrestricted. Every arm uses the same deterministic accumulation over consecutive sets of four. [Frozen schedules and paired verification](../../scripts/replay_inputs/generated_silu_minibatch_symmetry/README.md)

Complete quartets gave zero gradient. Label-balanced shuffled batches had nonzero input-weight gradient norms **0.0690–0.0887**, verified against the exact signed first moment. The two AdamW shuffles solved **360/384** and **349/384** strict shifted quartets, versus **0/384** for complete groups. With the same exposures, SGD solved **0/384** under either shuffle. Its four-view projection showed partial correct signs even when the raw scores missed. This establishes a causal batch-composition effect on the generated fixture independently of class imbalance and floating-point drift. [Full matched outcomes](../../results/general_benchmarks_evidence_loss/ld-generated-silu-minibatch-symmetry.json.gz)

## LD06/LD12-E069 · Verify archived Wikipedia revisions and literal named sections

Replay the committed page group and aggregate endpoint counts, then fix a new exact endpoint commitment before retrieving any bodies. All **20** unique main-slot revisions passed the publisher size and SHA-1 checks, totaling **20,550** bytes. Independent strict literal parsers agreed and found just **one** eligible dated pair, with **two** unchanged named sections and **seven** retained entries. No qualifying addition, removal or one-to-two owner transition occurred on those sections. The other **11** pairs lacked enough qualifying evidence to measure the strict endpoint. [Bounded source check and exact lock](../../scripts/replay_inputs/wikimedia_literal_membership_development/README.md)

A distinct generated fixture checks whether whole-page alias lists in the unheaded lead qualify without relying on transcluded markup. It recovered four of nine groups skipped by the named-section rule in that fixture. The prospective lead rule defines a separate source membership scope. [Generated lead-list check](../../scripts/replay_inputs/wikimedia_literal_membership_lead_prospective/README.md)

## LD09-E009 · Qualify a fresh symmetric-context candidate roster

Exclude every original blinded family. From **555** fixed donor pairs, require each role to expand by exactly four original tokens on either side, remain equal after isolated tokenization and preserve the 32-token witness-to-donor gap. Keep donors outside every annotated span and the literal qualifier veto. Keep witnesses from touching newly reached evidence annotations. This retained **127** rows across **88** distinct families, including **21** with contradiction examples. Four distinct hypotheses each admit a width-matched entailment and contradiction without reusing source families. [Training source geometry and receipt](../../scripts/replay_inputs/contractnli_fresh_joint_geometry/README.md)

The separate eight-tokens-per-side sensitivity retained **104** rows and **14** contradiction families. The primary fixed-pair capacity supports a small new blinded review and falls below the larger 28-contradiction goal. Contextual witness sufficiency, true donor irrelevance and natural model quality remain to be measured. The official development and test archive members are still unopened.


## LD05/LD12-E070 · Check how much of the dense gain comes from large families

Keep the original dense and lexical predictions fixed and regroup paired cases by source and role-family dependence. One group contained **72/81** cases in discovery and one contained **46/80** later. At the original sample sizes, GTR gained **45.68 points [0.00, 49.38]** and **20.00 points [−3.03, 27.89]** under the conditional paired cluster bootstrap. Removing the largest group left gains of **22.22 points** on nine cases early and **8.82 points** on 34 cases later. Adding exact normalized cue edges did not change the grouping. [Frozen sensitivity and paired arithmetic](../../scripts/replay_inputs/debian_balanced_gtr_family_influence/README.md)

The later gain is descriptively **25.68 points** smaller. There is one calendar block at each date scope and a heavily connected case graph. Learned transfer or general performance cannot be estimated precisely from these two source blocks. The replay selected no new thresholds.

## LD06/LD12-E071 · Verify literal lead-list changes on the same dated bodies

Keep the exact 20 previously qualified immutable bodies and apply the separately frozen whole-page lead-list rule. All bodies again match the publisher's size and SHA-1. Two independent narrow parsers agreed. One of six early pairs has a complete unchanged roster. One of six later pairs has a complete roster with a counterpart-anchored literal addition. No qualified exact one-to-two transition or removal occurs. Ten pairs remain unresolved under this grammar. Both gates require at least two independent qualifying groups in each cohort and miss. [Bounded lead replay and counts](../../scripts/replay_inputs/wikimedia_literal_membership_lead_development/README.md)

This result measures explicit source-authored list membership. Semantic alias validity, omission in unresolved structures and learned address recovery require separate evidence.

## LD09-E010 · Review eight fresh symmetric-context families

On the publisher's training member, use four fresh matched entailment–contradiction strata from the qualified +4/+4 rows. Each independent packet has an opaque code, one isolated excerpt and its hypothesis, with no provenance labels. Two separately tasked assistant readers from the same underlying model family agree on **23/24** tags. Both reviewers confirm **3/8** witnesses and call **12/16** individual donors irrelevant. **2/8** families pass all conditions, both entailment. No contradiction witness receives a contradiction tag. [Frozen protocol, custody verification and exact count replay](../../scripts/replay_inputs/contractnli_fresh_context_review/README.md)

This closes the fresh local pilot with a stop for larger balanced fitting. The original and fresh reviews use distinct families and screen rules. Identifying a context effect requires a matched contextual intervention, and establishing independent reference validity requires additional qualified witnesses or domain expertise. Source development and test stay sealed.

## LD09-E011 · Preserve an old read while updating overlapping values

On two fixed uniform top-eight reads, varying retained overlap separates the old output constraint from a freeze on each old value. Projecting the new direction orthogonally to the old read preserves that old scalar. At seven of eight shared values, freezing takes **44** updates to reach 1% of the new residual, versus **23** for equal-step projection. Norm-matched projection takes **10**, and rate-matched projection takes **3** while using **2.066×** the native update norm. Native takes **3** and shifts the old read by **1.640625**. The closed form matches all direct generated trajectories to **6.22 × 10⁻¹⁵**. [Matched projection and numerical controls](../../scripts/replay_inputs/overlapping_fixed_reads/README.md)

Learned weights, additional old reads and read or route motion alter the guarantee. Coincident reads with incompatible targets cannot both succeed under exact retention.

## LD09-E012 · Measure retention on unseen reads using the same addresses

Keep the old union of 32 addresses, the new seven-of-eight overlap, and the plain gradient step fixed. At ranks **4, 8, 16, 24, 32**, the projected update takes median **5, 6, 10.5, 17.5, 44** steps to reach 1% residual. Every observed and in-span mixture old read remains fixed within **7 × 10⁻¹⁵**. On 256 fresh same-union uniform old reads per seed, the median RMS drift across those ranks is **0.1671, 0.1730, 0.2099, 0.2218**, and at most **2 × 10⁻¹⁵** at full rank. Freezing all old addresses takes **44** and gives zero drift; native takes **3** and gives median RMS **0.2567**. [Six-seed generated rank sweep](../../scripts/replay_inputs/fixed_read_projection_generalization/README.md)

The update's dot product with the unseen coefficients depends only on their component orthogonal to the protected span. Covering the entire union removes both the old drift and the new fit speedup in this fixture.

## LD09-E013 · Put a worst-case budget on unobserved old reads

Separate the novel-address update from the null-projected part on shared addresses. Any old read in the observed span stays fixed. To bound all unseen uniform top-eight old reads, the two extremal drifts are attained by averaging the eight lowest or highest old-value displacements. Choose the largest feasible blend analytically, before evaluating sampled old reads. An independent small exhaustive control checks **43,680** subsets. [Guaranteed update family and eight-seed replay](../../scripts/replay_inputs/fixed_read_drift_budget/README.md)

A **0.01** cap on every old read leaves all tested ranks at the frozen median **44** steps. At **0.10**, ranks four, sixteen and twenty-four take **39**, **40** and **42**, respectively. Unrestricted projection in the same panel takes **5.5**, **11** and **23.5**. The small uniformly certified budget therefore gives much less improvement. The result measures the fastest tested blend at a shared step and leaves room for a better direction within the constraint set.

## LD10-E008 · Verify joint convergence of orthogonal fixed reads

One plain least-squares update changes another fixed read by the product of the current residual, step size, and the inner product of their coefficient vectors. Lean verifies the active orthogonality criterion, commutation, and an exact finite-path representation by per-read exposure counts. If every read's exposure count grows without bound and its step is in the strict scalar contraction interval, the full finite-family state converges to a common solution. The same package verifies the rank-one projected old-read preservation and new residual multiplier. [Eighteen scoped Lean statements and axiom audit](../../scripts/replay_inputs/orthogonal_fixed_reads/README.md)

## LD03-E005 · Check an acquisition gate before opening the Fourier intervention

Train parameter-matched wide dot and learned-bank decoders on generated prime-31 addition, with both operand orders kept inside each unordered group. The three paired CPU seeds match **786,432** labels and **6,144** steps across arms. All six models reach **100%** fit accuracy. Zero seed pairs satisfy sustained **90%** grouped development at both scheduled ages. Endpoint differences are **+12.16, −9.46, −1.35 points** in learned-bank minus wide-dot order. The final split stays sealed. An independent reload reproduces all six fit and development endpoints. [Acquisition and arithmetic Fourier fixture](../../scripts/replay_inputs/modular_smallprime_fourier/README.md)

The synthetic prime-13 preflight verifies norm-matched Fourier and random intervention controls. The fitted models never reach the gate for that mechanistic test. Five of six development curves still rise over the last interval. The next design reserves common development and final groups first, then varies the unique fit coverage at matched labels and records a fixed longer endpoint.

## LD09-E014 · Minimize the update norm with a guarantee on all uniform old reads

The new fit shares seven of eight old addresses and requires a unit output shift. Compare address freezing, a novel/shared blend, and the certified smallest-norm displacement that preserves all observed old reads and keeps every possible uniform top-eight old read within the cap. All candidates use the same progress-to-norm normalization and scalar step. A cut solver checks feasibility over the full family and uses its subset's dual for an optimum certificate. Across **288** cells its largest relative primal–dual gap is **2.24 × 10⁻¹²**. At cap **0.05**, both the blend and optimum take **40** median steps at ranks four and sixteen. Zero of 12 and one of 12 seeds, respectively, improve. The five-step, nine-favorable-seed gate misses. [Frozen comparison and optimum check](../../scripts/replay_inputs/fixed_read_minimum_norm_budget/README.md)

A symmetry relaxation explains the small gain. The observed partition forces the old displacements to sum to zero. Averaging cap constraints bounds the shared group's contribution to the new output by **25/24** times the cap. At cap **0.01**, even the relaxed problem needs at least **43** steps, versus **44** for exact freezing. At cap **0.05**, it needs at least **40**. The relaxed lower bound is attained by a group-constant direction under its weaker constraints. The setup cost of the optimizer alone has median **11.9 ms** in the local nontrivial solves. [Exact rational bound and code](../../scripts/replay_inputs/fixed_read_minimum_norm_budget/lower-bound-audit.json)

![The left panel shows drift on fresh old fixed reads at partial protected ranks. The right panel shows median steps under rising old-output caps, with the certified optimum close to the simple blend at rank sixteen.](figures/fixed-read-retention-tradeoff.png)

## LD10-E009 · Prove what protects a previously unseen read

For an update confined to the orthogonal complement of an old-read span, Lean proves that any fixed scalar read inside the span keeps its output. The exact unseen-reader drift is the inner product of its uncovered coefficients with the net update. Cauchy–Schwarz bounds its absolute value, and aligning that update with the uncovered component attains the norm-budget bound. A new fixed projected-gradient step has an exact cross-read drift and a contraction factor governed by the new reader's projected coefficient norm. [Seven scoped Lean statements and axiom audit](../../scripts/replay_inputs/projected_read_drift/README.md)

## LD09-E015 · Qualify a different publisher training source for local refutation

The independently authored HealthVer annotation train file has **3,782** support, **2,411** refutation and **4,397** neutral rows. Coalescing exact normalized claim, evidence, topic and question links leaves **64** components. A proposed same-claim quartet requires opposing labeled snippets and two distinct annotated-neutral snippets. It admits **136** claims without a width restriction, **56** in the same width band, **six** within four words and **zero** at equal width. With separate class-specific cases the near-width graph gives an upper bound of seven candidate families per decisive class. [Publisher training-only source and exact counts](../../scripts/replay_inputs/healthver_train_source_geometry/README.md)

The released training file lacks report identifiers and offsets. The neutral annotation leaves donor irrelevance unresolved. This source misses the matched refutation-family gate before blind review or model fitting.

## LD10-E010 · Verify the worst-case drift of every uniform old read

The sum of any $k$ distinct coordinates is bounded by the first and last $k$ sums after sorting, with equality at the two endpoint subsets. Lean proves the sharp absolute mean bound, including duplicate displacement values at distinct positions. For $0<k<n$, exact preservation of every uniform read forces all $n$ old changes to zero by comparing two reads that differ by one coordinate. [Ten scoped Lean statements and axiom audit](../../scripts/replay_inputs/uniform_read_drift/README.md)

Under a cap $d$ and zero total old displacement, a read using $k-1$ old addresses and one new one gets at most $d(n-k+1)/(n-k)$ absolute contribution from its shared addresses. The proof averages each completion of those shared addresses to an old uniform read. For 32 old addresses and $k=8$, the multiplier is **25/24**. The result holds in exact arithmetic without assuming an ordering of the old coordinates. [Overlap proof and fixed-step application](../../scripts/replay_inputs/fixed_read_minimum_norm_budget/README.md)

## LD03-E006 · Compare pair coverage and repetition at two fixed ages

On a fresh shared prime-31 roster, compare **396** versus **347** distinct fit pairs with separate development and final sets of **50** unordered pairs each. The two conditions match answer and operand-order position at all **9,437,184** audited slots across the three seed schedules. The lower condition substitutes same-answer, same-orientation fit pairs where needed. This changes pair coverage and repetition jointly at the same ordered label exposure. A final group passes only when all its operand orders are correct. [Locked study, paired curves and independent replay](../../scripts/replay_inputs/modular_coverage_exposure_followup/README.md)

Higher minus lower coverage strict accuracy favors higher coverage at **6,144** updates in both seed-averaged comparisons, by **6.00** points in K1 and **20.67** in widened dot. At **24,576** updates the signs reverse to **−24.67 [−46.67, 0.00]** and **−7.33 [−26.00, +6.67]**. K1's late equal-group NLL is **1.425 nats [0.014, 3.038]** higher with the broader stream. All four strict-accuracy intervals reach zero. All intervals resample the three seed pairs and 50 common final groups on this one generated roster. They do not account for variation across roster constructions.

Only **one of three** high-coverage paired seeds clears the sustained development gate, below the required two. All **24** previously locked acquisition scores replay exactly. The Fourier direction and ablation phase stays closed. The next comparison will fix the roster and vary only within-answer repetitions at the same ordered target exposure.

## LD05/LD10-E072 · Move the required product cues between query and key

The target stays $a=uv$ throughout. Raw affine dot has access to a bilinear product when one factor is on each side. With both cues in the query and two fixed keys, the raw margin is affine in the cues. With a fixed query and both cues on the key side, the shared cue direction cancels out of the raw candidate difference. The candidate-specific key norm can supply that missing contrast. Lean proves the sharp **two-of-four** raw result for the fixed-query, shared-slope representation and gives an exact affine cosine construction with scores **1** and $1/\sqrt{5}$. [Exact constructions and 13 scoped Lean statements](../../scripts/replay_inputs/key_norm_binding/README.md)

Across **144** matched CPU fits with **2,008** parameters per arm, raw affine solves **1,536/1,536** fresh split quartets and **0/1,536** on each colocated-cue placement. Raw SiLU on the side containing both cues solves all **1,536** corresponding quartets. Affine cosine solves all **1,536** key-side quartets as well. The same pattern holds under doubling of the nuisance scale. [Six-seed factorial and sealed checkpoint selection](../../scripts/replay_inputs/binding_query_key_placement/README.md)

On **3,072** new key-side groups at the six fixed affine cosine checkpoints, key-only normalization reproduces every success. Equalizing or exchanging the candidate denominators reduces strict success to zero, as does scoring the norms by themselves. The learned numerator and denominator contribute together. The generated cue-coordinate results identify a sufficient representation and exact scoring mechanism. Translation to native-text binding remains open after the original frozen-encoder comparison. [Fresh fixed-weight intervention](../../results/general_benchmarks_evidence_loss/ld-generated-binding-key-normalization.json)

## LD05/LD13-E073 · Verify ordered lookup after caching normalized keys

Compare float32 raw dot followed by cached reciprocal multiplication with lookup on a pre-scaled key matrix. Exact real rankings agree, while even the continuous finite-precision cases show **eight** changed prefix orders. Overall the unchecked path changes **2,556/7,380** ordered rankings and **2,461** memberships, concentrated in the deliberate top near-tie groups. A roundoff allowance, minimum-gap check and full-shape reference fallback give exact ordered parity on all 7,380 rows. [Frozen case grid and deterministic replay](../../scripts/replay_inputs/cached_normalized_rank/README.md)

At the four registered continuous 4,096–16,384-key operating points with 8–32 queries and a top-64 prefix, every batch falls back. Paired medians run **1.986–2.189×** as long as the baseline, while the unchecked path ranges **0.982–1.014×**. The extra cache uses **1,536 bytes per key**. The tested optimization misses the speed gate and leaves the cached reciprocal reference as the qualified path for this generated CPU workload.

## LD09-E016 · Separate natural hypothesis changes from evidence changes

Select the exact training annotation from the pinned author archive and verify member bounds, CRC, byte size and SHA. Source counts cover **1,700** labels with **850** in each class, **851** distinct reports and **499** source-connected families. All **128** equal-line opposing pairs link to exactly the same evidence indices. These annotations support a shared-context, changed-hypothesis control. Four families also meet the restricted annotation-only internal-gap geometry before reading any report. [Verified train-member counts and ZIP range replay](../../scripts/replay_inputs/nli4ct_train_source_geometry/README.md)

In a separate exact same-query audit, all **eight** opposite-label statement strings point to identical reported context and gold indices. Zero have distinct annotated context. Thus the train annotations provide no confirmed source-switch witness under the exact clause. Genuine donor text, token-width matching and witness sufficiency remain unqualified.

## LD03-E007 · Change repetitions while keeping every training pair

Use a new prime-31 split with **396** unordered training pairs and **50** each for development and final. Both streams expose all 396 pairs and match **9,437,184** ordered label-and-orientation slots across seed schedules. In the skewed treatment, redirect three of four visits to 49 preassigned rare pairs after the first full pass, to common pairs from the same label and orientation stratum. This redirects about **9.62%** of late training events while keeping all candidates in the training data. [Locked repetition profile and exact replay](../../scripts/replay_inputs/modular_fixed_roster_repetition/README.md)

At **24,576** updates, strict skewed-minus-balanced final accuracy is **+28.00 [−19.33, +96.00]** points for K1 and **+4.67 [−6.67, +18.00]** for widened dot. Individual K1 changes are **+98, −20 and +6**. Equal-group NLL differences are **−2.638 [−8.242, +0.911]** and **−0.116 [−0.858, +0.681]**. All 12 fits exactly solve their training groups. The late and age-interaction intervals include zero, and both registered improvement gates miss. Repetition affects individual learning trajectories at fixed coverage. The direction and the earlier reversal across coverage conditions remain unresolved. [Paired point estimates, intervals and 24 sealed checkpoints](../../results/general_benchmarks_evidence_loss/ld-modular-fixed-roster-repetition.json)

## LD09-E017 · Check whether the NLI4CT source reports qualify as train-only

The train annotation census admits **127** distinct same-context hypothesis pairs after excluding an identical decoded-text conflict. Freeze eight source-family pairs covering four ordinary and four internal-gap cases. The author materials describe separate annotation splits and leave report-level exclusive train membership unverified. The public archive places test-referenced trial reports in the same report collection. Stop with **zero** report payload requests. [Frozen sample commitment and boundary decision](../../scripts/replay_inputs/nli4ct_report_split_boundary/README.md)

## LD10-E011 · Separate historical and moving-read drift exactly

A value update orthogonal to the current old coefficients preserves that old score during the step. Lean shows that a historical score still accumulates inner products between the update and the difference from the historical coefficients. For a changing evaluated read, the endpoint also contains a separate coefficient-motion term at every step. Both terms have cumulative norm bounds. The exact two-step switch fixture preserves both current scores at their respective steps and changes the historical and live endpoint scores by **one**. [Ten verified statements and an attained bound](../../scripts/replay_inputs/moving_read_drift/README.md)

## LD09-E018 · Test train-time protection under a moving old read

On 64 generated values, compare five update rules under an old scalar read that turns within a fixed plane or precesses around its historical direction. At registered old–new overlap **0.875** and old rotation up to **0.2 radians**, preserving the current read takes **22** median steps to a 1% new residual and allows **0.02236** historical drift. Joint projection preserves the historical output and takes **28.5** steps. The moving read still evaluates the learned values differently from the original values by **0.3055** at the maximum along a median path. Correcting to the original-value live score at each update reduces that drift to **0.0208** and takes **57** steps. [Five-arm comparison and exact endpoint replay](../../scripts/replay_inputs/moving_read_updates/README.md)

The exact decomposition checks run across **1,600** trajectories with **57** first-threshold times censored at 256 updates, all outside the primary cell. These limits concern fixed new coefficient vectors and scheduled changes to old reads. Learned routing may change both.

## LD10-E012 · Verify when a new read converges under moving protection

Fix the new read and target while its update direction is projected against whichever old span applies at each realized step. With $\alpha_t=\eta_t\lVert P_tb\rVert^2$, Lean verifies the exact residual product $r_T=r_0\prod_{t<T}(1-\alpha_t)$. For $0\le\alpha_t\le1$, its magnitude is at most $|r_0|\exp(-\sum_{t<T}\alpha_t)$. Diverging cumulative strength therefore suffices for convergence, even with some very weak steps. If also $\alpha_t\le q<1$, the corresponding lower envelope is $|r_0|\exp(-\sum_{t<T}\alpha_t/(1-q))$. With bounded accumulation and nonzero initial error, a positive floor rules out convergence under that gap. [Twelve scoped Lean statements and audit](../../scripts/replay_inputs/scheduled_projected_read/README.md)

## LD05/LD10-E074 · Use local anchors to test transfer across cue orientations

Each generated family has independent local cue axes. Four orientation worlds share the identical raw inputs and change visible anchor signs. An opaque deterministic ranker can solve at most half the orientation decisions. With orthogonal nuisance, multiplying the two local anchor inner products gives the correct signed score exactly. Lean verifies ambiguity with zero or one visible anchor, exact both-anchor binding, and invariance under independent isometric coordinate changes on the two sides. [Twelve scoped Lean statements and audit](../../scripts/replay_inputs/local_orientation_binding/README.md)

Across **36** matched fits with **3,282** parameters per head, concatenated anchors with SiLU solve **1,152/1,152** new groups in the trained coordinate support. They solve **0/1,152** where the cue and nuisance features occupy disjoint coordinates. Add a local anchor dot product to each side of the same input shape. Both the affine and SiLU heads then solve **1,152/1,152** groups in each scope. Reversing the visible query anchor drops every strict group to zero. [Sealed six-seed results and replay](../../scripts/replay_inputs/binding_anchored_orientation/README.md)

The designed support shift tests invariance of the supplied feature map, with anchor validity guaranteed by construction. Natural text still requires a reliable observable anchor in the first place.

## LD05/LD12-E075 · Check literal anchor access on the old training-only text

On the original **768** publisher-train HotpotQA fitting quartets with authored assignments, use only request, note and displayed title strings to locate both title spans and the unique shared role token. All **3,072** views parse. A nearest-title rule solves **192** groups. Clause separation followed by distance solves **575** and returns **2,686/3,072** correct views. Every candidate swap is consistent, and removing the note makes the rule abstain on every row. The **74.87%** strict clause result misses the **85%** training-only floor. [Frozen prediction interface and count-only replay](../../scripts/replay_inputs/binding_literal_anchor_census/README.md)

This separates literal anchor availability from relation resolution in an already observed corpus. Independent grammar families and native evidence require new qualification.

## LD09-E019 · Qualify author-annotated conflict sources without opening their pages

In the exact AVeriTeC publisher training file, **195 of 3,068** rows carry a conflict verdict. **90** have separately identified extractive answers from different pages and hosts. **69** also have matching archive URL metadata for both sources. Those 69 give **53** exact claim/page components and two components after linking through every common evidence host. Zero have two qualifying archive captures already dated at the recorded claim date. Capture time alone leaves actual first publication unresolved. [Training-only provenance census and replay](../../scripts/replay_inputs/averitec_train_source_provenance/README.md)

Only one same-claim, opposite-verdict cross-date family qualifies, below the eight-family threshold. The files support a source and stance feasibility study. Independent evidence page provenance and genuine conflicts are still unverified.

## LD12-E076 · Check event revision source capacity and publication metadata

The USGS detail API exposes superseded same-key origin estimates. The 13-event predeclared sample yields **10** complete details, **nine** coalesced event families, **31** same-key version rows and **21** adjacent typed pairs. Exact magnitude changes on **two** pairs. A matched stable control in a distinct family is available in **one of four** time-geography blocks. All incomplete details occur in one other block, leaving an optimistic bound of two matched blocks below the required three. [Original and bounded repair receipts, matching and typed source controls](../../scripts/replay_inputs/usgs_origin_revision_source/README.md)

The observed time is product creation, and first-public visibility is unverified in all four blocks. This gives limited retrospective revision geometry and stops the public-as-of study before a model comparison.

## LD09-E020 · Find a genuinely disjoint set of proposed conflict sources

For the 69 AVeriTeC cases with two matching archive metadata records, construct **173** distinct feasible host, page and claim-component choices. Exact packing finds **49** independent families with no selected host or page reuse. A matching anonymous 49-class upper certificate covers all 173 choices. An independent integer solve gives the same optimum. Requiring every reported host and page to be disjoint across chosen claims lowers capacity to **43**, still above eight. Grouping transitively on any evidence host throughout the source table leaves two components and gives a different, stricter estimand. [Anonymous exact certificate and separate source scope](../../scripts/replay_inputs/averitec_source_host_packing/README.md)

The witness establishes room for a source feasibility audit. Stance, underlying source rights, archival chronology, and content sufficiency remain to be checked separately. No external evidence page has been opened.

## LD05/LD10-E077 · Certify anchor predictions when their inputs can move

The pairwise margin is the product of the query-anchor and key-difference–anchor dot products. Lean establishes a two-argument norm error bound for each factor. The difference of the key errors removes any additive shift common to both candidates. Requiring both factor signs to be strict preserves the original ranking. [Nine direct-bound Lean statements](../../scripts/replay_inputs/anchor_margin_stability/README.md)

For a tighter test, measure the admissible directions in each input ball. Each half-angle is the arcsine of radius divided by the observed vector norm. Their sum must stay strictly below the original angle's distance to a right angle. Lean verifies the strict sign criterion and a tangent example attaining the single-cap bound. [Nine angular Lean statements](../../scripts/replay_inputs/angular_dot_certificate/README.md)

On the generated six-seed 16-dimensional isotropic cell with noise scale **0.4**, the direct bound certifies **69.53%** and the angular rule **97.53%**. In a separate condition with identical noise added to both candidates, the conservative independent error budget certifies zero. With documented cancellation it certifies **97.53%**. Across **221,184** generated presentations, neither rule certifies an incorrect choice. The replay constructs **9,973** concrete tie witnesses inside the tested error balls. The radii are given by the fixture. Natural-text uncertainty needs an independent calibration. [Frozen uncertainty grid and exact replay](../../scripts/replay_inputs/anchor_uncertainty_angles/README.md)

## LD05/LD13-E078 · Remove inverse trigonometry and time the whole ready-embedding path

Replace normalized angle sums with exact sine/cosine addition and a narrow reference fallback. The compiled score checker preserves both factor decisions on all **371,040** audited pairs, with **4,800** factor fallbacks confined to the deliberately near-boundary inputs. After dot products and norms are ready, it reduces paired median operator time by **71–72%**. Lean verifies equivalence to the arcsine criterion under the required cosine branch guard and gives a counterexample without the guard. [Eight Lean statements](../../scripts/replay_inputs/algebraic_angular_guard/README.md) · [Compiled kernel, exact boundary checks and repeated timings](../../scripts/replay_inputs/anchor_angle_kernel/README.md)

A separate ready-embedding replay uses fresh cases and includes the full dot, norm and packing cost. It matches all **745,472** factor decisions. With the existing NumPy preparation, it lowers median total time by **6.43–16.39%** and misses the registered 10% improvement at the largest 64-dimensional shape. Joint C++ dot-and-norm accumulation shared by both scoring arms gives **17.85–41.31%** reductions for the algebraic arm and clears the target in all **36** paired timing blocks. This is an exact-decision, generated local CPU comparison from ready embeddings. [Matched raw-input timing and parity](../../scripts/replay_inputs/anchor_angle_raw_e2e/README.md)

## LD10-E013 · Separate scalar convergence from parameter convergence

On two values, protect the read perpendicular to the current step direction and fix the new read to the first coordinate. A harmonic projected strength of $0.25/(t+1)$ brings the new residual to zero in the exact limit. Its lower envelope still leaves nonsummable positive motion in the orthogonal value. At **262,144** updates the new residual is **0.03606** and the other value has grown to **31.7828**. Under summable strength $0.25/(t+1)^2$, the residual stays positive and orthogonal motion also diverges. The constant-direction control converges in both coefficients. [Exact limiting argument and three verified FP64 traces](../../scripts/replay_inputs/projected_value_dynamics/README.md)

## LD10-E014 · Keep projected step strengths fixed while changing direction signs

The objective is the fixed squared target error plus $\lambda y^2/2$ on the orthogonal value. Its optimum is $(1,0)$ for every positive $\lambda$. At each step, the two paths have identical squared new-read access. One retains the positive transverse sign, and one alternates. At $\lambda=0.6$, the residuals at **262,144** updates are **0.78942** and **0.01315**. With $\lambda=0$, their new predictions match at all sampled ages while the unpenalized nuisance values differ. [Paired generated trajectories and independently derived limits](../../scripts/replay_inputs/projected_value_dynamics/README.md)

In the always-positive path, an exact local slope invariant and objective descent leave a positive limiting residual for every fixed $0<\lambda\le0.6$. In the alternating path, the determinant of each pair of directions gives a lower bound on energy removed. The resulting cumulative relative contraction forces both coordinates to their optimum. Lean verifies the two-step energy inequality and the fixed-slope invariant. [Sixteen Lean bridge statements and audit](../../scripts/replay_inputs/two_step_projection_energy/README.md)

## LD09-E021 · Check provenance of eight preselected conflict families

Freeze eight AVeriTeC families with 16 distinct declared hosts. For the six claim dates present, all **12** date-comparable cited captures occur later. Two origin-header checks and one exact source archive-index check produce no authenticated permanent source version with the needed chronology and established access framework. The earliest source publication remains unresolved. All **eight** families remain pending and evidence-body requests stay at **zero**. [Count-only rights and provenance receipt](../../results/general_benchmarks_evidence_loss/ld-averitec-eight-source-metadata.json)

## LD12-E079 · Check whether alternative publishers support fixed-date revision comparisons

**SEC 13F.** The first fixed historical master-index request returned **403**. No filings or holdings were examined, and restatement capacity is unmeasured. The publisher documents separately that assignment and acceptance timestamps leave first website visibility unresolved. [Bounded stop and publisher sources](../../results/general_benchmarks_evidence_loss/ld12-sec13f-metadata-source-scout.json)

**ALFRED.** The publisher documents a day-level assigned vintage based on original source, provider, or FRED availability in that order. Its service terms restrict use for machine-learning development. The audit stops before series nomination, observation access, or credential requests. [Source terms and clock receipt](../../results/general_benchmarks_evidence_loss/ld12-alfred-vintage-terms-preflight.json)

**TimeQA.** The author archive verifies a separate, pinned training member. It could provide an entity-disjoint replication of prior valid-time retrieval, subject to overlap checks. The source defines when a fact was valid and lacks separately observed versions and arrival times for a fixed reference date. No training rows were opened for this check. [Source and benchmark dependency receipt](../../results/general_benchmarks_evidence_loss/ld12-timeqa-author-train-dependency-preflight.json)

## LD05/LD10-E080 · Calibrate angular uncertainty across families and repeated inputs

With eight views per source family, calibrate the maximum standardized displacement across the whole family. Under exchangeability the rank-184 threshold from 192 calibration families gives a marginal family miss bound of 9/193. Lean verifies the finite uniform held-out rank statement with ties and the equivalence between a family maximum exceeding its threshold and at least one view exceeding it. On the first generated holdout, pooling gives **89.27%** family containment and calibration by family maxima **95.76%**. The **6.49-point** gain misses the eight-point gate. The family-max rule accepts only **32/98,304** individual decisions. [Grouped calibration replay](../../scripts/replay_inputs/anchor_family_calibration/README.md) · [Ten Lean rank statements](../../scripts/replay_inputs/grouped_calibration_order_statistic/README.md)

On six new generated seeds, use agreement across independent perturbations to estimate a per-case scale, and calibrate its family maximum on a disjoint sample. Four observations give **96.51%** complete family containment and certify **62,073/73,728** decisions (**84.19%**) with zero errors in the nominal panel. A 1.8× perturbation increase that also scales the observed proxy preserves containment and reduces acceptance to **37.09%**. When affected families share the wrong anchor across all observations, four observations accept **12,794** wrong decisions among **62,065** acceptances (**20.61%**). All wrong acceptances have a failed simultaneous radius bound. Independent repeated perturbations can adapt to variation in scale. A shared identity error needs an independently informative check. Both replays cover generated vectors and leave encoder or anchor extraction cost and real-data calibration open. [Blind generated outcomes and stress conditions](../../scripts/replay_inputs/anchor_family_calibration/README.md#estimate-each-presentations-scale-from-repeated-observations)

## LD13-E081 · Check which theorem statements can supply witnessed retrieval labels

Pin Lean and Apache-2.0 Mathlib v4.23.0. Extract named references from checked theorem proofs with two independent scans. A candidate witness is an earlier theorem from the same namespace and file with a direct occurrence in the target proof and none in the target type. Matched controls have no direct occurrence in either expression. A label witnesses one checked derivation. Other proofs, transitive use, and one-step applicability remain separate. The first three files provide greedy disjoint counts **9/7/2**. Exact packing raises the smallest to three under the original four-candidate geometry. [Initial source qualification](../../scripts/replay_inputs/mathlib_direct_premise_source/README.md)

Use three new home files and exact role packing at eight candidates, one witness and seven structurally matched controls. From 448 cached proof values, 426 declarations pass source checks and zero rely on `sorryAx`. The exact assembly gives **15/6/2** banks for order filters, matrix determinants and multiplicative subgroups. The registered three-banks-per-file gate misses on subgroups. Forbidding a shared direct named Mathlib dependency between selected target proofs leaves **21** banks in the joint exact optimum. At 16 candidates the ordinary exact counts fall to **6/1/0**. The release includes aggregate commitments and the proposed inference-visible split. No reader was scored. [Exact assembly and separate replay](../../scripts/replay_inputs/mathlib_premise_exact_assembly/README.md)

## LD05/LD13-E082 · Measure the angular certificate from device-ready and host-ready input

On Apple M5, compare the frozen fused float64 C++ path with a Metal float32 screen and float64 reference repair for flagged factors. Two phases match all **991,232** CPU factor decisions each. Per phase, **451** ordinary and **7,172** constructed boundary factors go to repair. These are empirical parity results on generated inputs. The Metal floating-point reduction lacks a verified whole-domain error bound. [Source, fidelity, and paired timing](../../scripts/replay_inputs/anchor_angle_metal/README.md)

A clean seven-block replay includes synchronization, return, and repair. At **64 dimensions and 65,536 pairs**, device-ready Metal takes **0.701×** the paired CPU time and passes 10% in all seven blocks. At 16 dimensions with the same batch, device-ready Metal takes **2.137×**. At 64 dimensions and 65,536 pairs, host-ready Metal takes **3.173×** with input conversion and transfer included. Host-ready Metal is slower at all four shapes. Both complete Metal paths miss the frozen criterion across the two large batches. [Full crossover table](../../scripts/replay_inputs/anchor_angle_metal/README.md)

## LD10-E015 · Prove a finite floor for a monotone projection tail

If the active slope $r_t$ stays nonnegative and nonincreasing, the value $y_t$ stays below $B$, and the step preserves $e_{t+1}+r_t y_{t+1}=e_t+r_t y_t$, then $e_t-r_t(B-y_t)$ is nondecreasing. Lean proves the finite lower bound $e_{T+n}\ge e_T-r_T(B-y_T)$. Under the additional finish bound $B-y_T\le e_T/\sqrt{\lambda}$ and the stated strict signs, the positive lower bound at a finite restart rules out convergence of the residual to zero. A second result verifies decay under a one-sided nonnegative energy recurrence with divergent accumulated contraction. An optimizer application must verify its path hypotheses. [Eight Lean tail-floor and energy statements](../../scripts/replay_inputs/projected_tail_floor/README.md)

## LD05/LD13-E083 · Replay the exact corpus selector on an AMD core

HiPerGator job **53676600** reran the frozen generated rank generator on one EPYC 75F3 core using NumPy 2.3.2. All **1,494** partial outputs match the stable full sort exactly. The naive partition control changes **282** ordered results. Complete fusion and ranking at 37,197 and 100,000 candidates uses **90.14% and 90.95% less** paired median elapsed time after both base rankings already exist. The timed batches contain 32 requests at each width. Both pass all fixed timing floors. The signed development comparison remains the measured result with actual corpus ranks, saving 18.5–20.1% after query encoding. [Generated replay, schedule, and portable verifier](../../scripts/replay_inputs/debian_exact_partial_rank/README.md#independent-hipergator-cpu-replay)

## LD10-E016 · Identify local orientation with a strict majority of known-sign controls

Lean shows that changing both the latent orientation and unknown reference signs leaves any number of raw observations identical. Even fixed positive controls can share an unbounded systematic error that hides a reversal. If each member of a strict majority has absolute error smaller than its fixed true margin, their signed votes identify the orientation with arbitrary statistical dependence. An exact-half example admits both orientations. A corrected target coordinate inherits sign fidelity when its own margin condition holds. The result is conditional on the known reference signs and on targets sharing the control orientation. [Eleven Lean statements and compiler audit](../../scripts/replay_inputs/known_sign_controls/README.md)

## LD13-E084 · Score two lexical methods on a blinded theorem-bank pilot

Render statement types with the pinned Lean kernel. Keep one target type, eight candidate types and opaque slots in the reader view. Hold theorem roles and source provenance separately. Two renderer processes reproduce the same types. In the 19 eligible banks from order filters and matrix determinants, one bank has two identical control types. The witness and target are distinct from each control in every bank. [Statement transport audit](../../scripts/replay_inputs/mathlib_premise_statement_transport/README.md)

Seal BM25 and character 3–5-gram scores before joining the checked direct references. Both give **10/19** at rank 1 and **15/19** at rank 3, versus exact slot-rotation controls **12.5%** and **37.5%**. MRR is **0.7000** and **0.6575**. On the 18 banks with distinct candidate types, the values are **0.6834** and **0.6829**. One witness shares a BM25 score with another candidate. Exact fractional averaging over its tied slots keeps the metrics invariant to candidate ordering. The panel has two files and supports a descriptive lexical baseline. A separate source-only screen across measure spaces, polynomial roots and complex algebra returns **12/4/0** exact banks at eight candidates, missing the three-bank floor for complex algebra. [Sealed ranking and exact tie scoring](../../scripts/replay_inputs/mathlib_premise_lexical_diagnostic/README.md) · [Separate source screen](../../scripts/replay_inputs/mathlib_fresh_three_qualification/README.md)

## LD12-E085 · Check older Mathlib tags for explicit alias revisions

Six immutable tags and twelve source files verify. The historical calendar-clock probe records HTTP 404 for its first older release object. The separate tag-order audit sees **0/2/7** explicit entering or leaving aliases and **0/0/1** stable controls across its three fixed path blocks. Even a cross-path upper bound misses two disjoint change/control pairs in every block. This measures explicit source spellings. It leaves source moves, compiled availability and first-public dates unresolved. [Exact source paths, digests and fixture replay](../../scripts/replay_inputs/mathlib_old_tag_alias_source/README.md)

## LD05/LD13-E086 · Qualify natural text with directed endpoint roles

The pinned FewRel training source has **44,800** human-reviewed author instances across 64 relations. Ten of the 21 preregistered properties are available. Reconstruct two disjoint source spans and require their normalized mentions to be unique in the sentence. Then pair contexts of the same property that place the directed source endpoint in opposite surface order, while forbidding any exact sentence or entity-ID reuse across the selected rows.

Creation, institution and place qualify with **472**, **352** and **318** pairs. Kinship contributes **311** secondary pairs from one property. The independent equal-length selection retains **404** pairs in the three qualifying families and **171** in kinship. The experiment reserves all official FewRel validation and test records and uses no article-level independence claim. Freeze disjoint family roles and inference-visible input transforms before training the matched orientation heads. [Publisher training source, span fixtures and capacities](../../scripts/replay_inputs/fewrel_role_source/README.md)

## LD05/LD13-E087 · Measure matched Q/K transfer on natural directed relations

Use **1,142** opposite-order natural FewRel pairs from three property-disjoint families and keep the separate **311-pair** kinship panel secondary. Pair five initializations and train four query/key activation layouts at the same parameter count, input features, pair exposure, optimizer, and candidate geometry. Select each arm's rate and checkpoint age on a different family before scoring its held-out family. The exact typed role complement policy is shared. An independent rebuild matches all 18 split files, all 360 checkpoints and numeric outcomes. [Fit locks, scope and replay](../../scripts/replay_inputs/fewrel_role_transfer/README.md)

Affine, query-SiLU, key-SiLU and both-SiLU give **41.59%, 40.10%, 41.81%, and 40.15%** strict pair accuracy with equal family and seed weights. Both-SiLU minus affine is **−1.44 points [−2.66, −0.16]** under a fixed-family, paired source interval. Only one seed improves and all three family averages decline. On creation affine gives **65.59%**, and on place **24.28%** against 25% for independent fair orientation. The results miss the registered transfer gate. Lean verifies why the typed complement and order changes preserve aligned margins, and proves zero strict pair accuracy for a deterministic reader restricted to equal static fields and opposite labels. [Scorecard by family and seed](../../results/general_benchmarks_evidence_loss/ld05-fewrel-role-transfer.json) · [Thirteen Lean parity and static-policy statements](../../scripts/replay_inputs/fewrel_paired_role_invariance/README.md)

Raw binary NLL is **1.57954** affine and **1.29202** both-SiLU. A retrospective diagnostic fits positive temperatures on the original development families, bringing the held-out values to **0.64963** and **0.65686**, with **0** rank sign changes. The original NLL gain is sensitive to score scaling. Role labels are from FewRel's directed annotations, with endpoint spans included at inference and mention identities masked in the primary comparison. Article provenance and independence from model pretraining remain unresolved. [Developed confidence diagnostic](../../scripts/replay_inputs/fewrel_role_transfer/README.md#confidence-diagnostic)

## LD05/LD10-E088 · Check orientation with four independent-in-information control roles

Add four fixed known-sign controls per eight-view generated family. Their shared additive errors are fully correlated. In the shared wrong-anchor panel, four repeats alone certify **2,266** affected decisions and get all of them wrong. With three or four valid controls, the plain and strict majority variants both recover all **2,266** accepted decisions with zero wrong. Two wrong controls lead to abstention. With three flagged wrong controls, the strict majority abstains on the affected families while plain majority accepts **2,266** wrong. Both fail when all controls share the same wrong reference without a valid error flag. The strict arm makes zero incorrect acceptances under the joint stated radius and control premises. These are generated stress results and the four added scalars assume independent reference information. [Frozen controls, aggregate and exact independent replays](../../scripts/replay_inputs/known_sign_control_majority/README.md)

## LD05/LD13-E089 · Compare exact batched Metal ranking with four CPU workers

The exact GPU selector and CPU controls return identical ordered top-128 rows on the generated adversarial and timed panels. A stored GPU tile reduction can beat the serial controls at eight queries and 37,197–100,000 candidates. Compare again against persistent CPU workers on a separate eight-query panel. Four workers reduce native serial time by **70.8%** and **68.5%** at those widths. Device-ready Metal takes **2.325×** and **1.590×** the four-worker time, and host-ready Metal takes **3.981×** and **3.047×**. At the larger exploratory 524,288 width, Metal is 14.3% faster on resident scores by paired median, with only three of seven blocks clearing 15%. Uploading scores makes Metal slower there. The Metal path misses the registered across-width gate against the serial references and the separate gate against four CPU workers. [Serial CPU and GPU comparison](../../scripts/replay_inputs/metal_exact_partial_rank/README.md) · [Four-worker follow-up](../../scripts/replay_inputs/metal_exact_partial_rank_parallel/README.md)

## LD10-E017 · Verify what a positive confidence scale can change

Positive scale preserves each signed decision and exact tie. The binary logistic loss is convex as a function of that scale, and the finite average is strictly convex if any margin is nonzero. The checked example gives 1/2 decisions right at mean loss $\log(12)/2$ and 0/2 right at the lower mean loss $\log(9)/2$. This explains why ranking and probability measurements give different information in the natural FewRel diagnostic. [Ten Lean statements](../../scripts/replay_inputs/positive_scale_calibration/README.md) · [Instructions and outcomes for fitted scale](../../scripts/replay_inputs/fewrel_role_transfer/README.md#confidence-diagnostic)

## LD05/LD13-E090 · Parallelize complete ranking requests at eight queries

Select 16 fresh cue-disjoint requests per signed development cutoff, with the candidate corpora and compatible cached GTR embeddings fixed. Parallelize complete requests on four persistent CPU workers while keeping one thread inside the score and sort libraries. All ordered dense and FP64 reciprocal-rank-fused top-128 outputs match for the **32** opaque requests. Both cutoffs clear the paired timing target in all seven blocks. At eight queries, median paired reductions are **50.8% and 49.4%** across the two cutoffs after query encoding. Running only the final selector in parallel reduces its own time by about 72–77% and contributes at most **1.9%** on the full stage. Single-request time stays near the existing path. Batching the FP32 score multiplication separately changes one dense order and one hybrid order at the later cutoff. The exact worker path keeps the original singleton score arithmetic. [Locked timing, order and process-core receipts](../../scripts/replay_inputs/debian_exact_full_rank_workers/README.md)

## LD05/LD13-E091 · Check a non-Wikipedia source for role-direction transfer

The bounded SciER and SciERC metadata checks leave their corpus provenance outside the declared source rule. For MuLMS, the authors document the source article licenses and train object. Check **7,538** sentences in **36** training articles. The frozen assembly accepts **12** opposite-order pairs across 24 distinct articles, four each in material use or form, observed property, and measurement setup. Every paired source uses a fixed relation and ordered endpoint type signature. The exact equal-type maximum is **16** pairs in material use or form and zero in both other families. A broad same-type transfer test remains unqualified. Type inference can help the mixed-type panel, and no learner was evaluated. [Source screen and pinned corpus audit](../../scripts/replay_inputs/scientific_relation_source/README.md)

## Priorities after the FewRel and ranking results

The matched FewRel comparison shifts LD05 toward the information in the relation and evidence representation. Preserving role and slot symmetry is an exact implementation property. Learning the correct orientation on a fresh relation family is the empirical bottleneck. Explicit role descriptions and four-view pooling recover substantial natural accuracy with frozen SmolLM3. The independent reader panel preserves four-view decisions under conservative calibration and saves only 6.16% of views. Reuse common prompt computation before dropping needed views. On matched full, anonymized and names-only inputs, Llama shows a positive sentence-context effect that SmolLM3 lacks at the registered criterion. Prioritize evidence edits that keep candidate identities visible and change the stated role. A different natural corpus still needs both provenance and type-control checks before supporting a broad replication. The generated voice transfer gate is insufficient for address following. Matched paired valid-key supervision restores generated address following. Measure its extrapolation at substantially greater distractor counts and preserve independent tests of invalid-address abstention.

For LD13 systems work, keep singleton arithmetic where exact score order matters and parallelize complete requests before spending budget on standalone selectors. Batched arithmetic and cache reuse need separate numerical checks. The measured ranking improvement currently starts after query encoding and ends at ordered candidate IDs.

For LD09–LD10 and LD12, prioritize inference-visible evidence ownership and verified changing source states. Generated control and convergence results specify conditions to measure. The film pilot reproduces four independent recorded changes at the two captured dates. Position-only and near-match native retrieval need separate controls. Shared wrong anchors and real optimizer trajectories remain separate empirical questions. [Current decisions and unresolved conditions](LEARNING_DYNAMICS_CLAIMS.md)

## LD05/LD13-E092 · Separate frozen role accuracy from prefix reuse

The untouched BF16 SmolLM2 reader scores **0/96** complete opposite-order pairs in both the literal and marker-only variants. It chooses physical slot B in **1,470/1,536** views. Aligning all four scores always assigns the subject to the earlier mention, for exactly **50%** accuracy at the source level. The result covers one fixed prompt family and an authored relation glossary. [Native accuracy and position audit](../../scripts/replay_inputs/fewrel_native_prefix/README.md)

Reuse the longest common token prefix for the four presentations, then score one full batch of suffixes with each layer's original positions. The padded full-batch comparison with the same final-token projection matches all **3,072** A/B logits bit for bit. One warmed natural quartet saves **42.37%** of prefill time, and a generated input with 512 more shared tokens saves **64.30%**. In a distinct clean timing on 12 blinded natural quartets, the paired median reduction is **45.2%** and all **96** timing pairs clear 15%. The median incremental MLX peak rises from **308.60 to 447.53 MiB**. The path copies the prefix keys and values into the suffix batch. These timings begin with the tokenized prompts. [Independent time, memory and exact decisions](../../scripts/replay_inputs/fewrel_native_prefix_warm_panel/README.md)

## LD05/LD06-E093 · Measure the uncovered part of new query descriptors

The fit-family descriptor spans have ranks **2, 2, and 5** in 97 features. Held-out descriptor energy outside the fit span averages **43.38–63.31%** by family. Out-of-span first-layer update energy relative to decayed initialization averages **31.5–31.8%** across heads. Restore only the complement weights to their decayed initialization. The archived training features preserve first-layer activations to the declared tolerance, while held-out strict EM moves from **41.59% to 40.17%** for affine and **40.15% to 40.32%** for both-SiLU. Keeping only the shared constant gives **43.15%** and **43.62%**. These are retrospective same-panel interventions. [Paired mechanism diagnostic](../../scripts/replay_inputs/fewrel_role_transfer/README.md#where-the-held-out-relation-features-lie)

## LD10-E018 · Locate the first-layer identifiability boundary

For an unrestricted linear layer and a nontrivial output space in finite dimensions, first-layer equality on all observed queries determines equality on their span. For a query outside it, take its orthogonal residual and form a rank-one linear perturbation. It changes the query activation by any prescribed vector and leaves every observed activation unchanged. A separate norm bound controls the change by the perturbation budget times the uncovered query norm. Unequal positive diagonal scaling can send a gradient outside its one-dimensional span, while scalar scaling preserves it. The empirical optimizer trajectory is a separate measurement. [Twelve Lean statements and audit](../../scripts/replay_inputs/query_span_identifiability/README.md)

## LD05/LD13-E094 · Test explicit semantic role wording before fresh natural scoring

On ten generated opposite-order pairs, the generic prompt scores **0/10** complete pooled pairs, explicit role names **2/10**, and complete candidate role assignments **1/10**. All three remain at zero in the strict unpooled test. Neither explicit variant reaches the six-pair criterion, so the **64** disjoint natural pairs stay sealed. The failure concerns the fixed SmolLM2 checkpoint and next-token A/B scorer. [Generated wording comparison](../../scripts/replay_inputs/fewrel_native_prefix/prompt_role_repair/README.md)

## LD05/LD13-E095 · Qualify span-role pairs with human eRST annotations

Inspect the pinned, license-qualified author training documents across four genres. From **47** article-disjoint texts and **694** primary annotations in four fixed edge labels, **329** exact two-EDU cases survive. Require each comparison to share its native grouped relation and genre, use opposite role order and use distinct articles throughout. The frozen panel has **12** pairs across **24** distinct articles. The larger joint exact capacity is **21** pairs. Condition's no-marker portion allows at most **three** pairs, below the four-per-family gate. This qualifies natural discourse partners and leaves a broad marker-independent panel open. [Licensing, source-only exact packing and dependence](../../scripts/replay_inputs/erst_discourse_role_source/erst/README.md)

## LD05/LD06-E096 · Compare semantic, permuted, and constant query features

Keep all candidate features, supervision, model shapes and seeds fixed. Refit the same four activation arms with a frozen GTR relation vector projected to the original signed-hashing size, a permutation of those vectors, and a constant. The primary affine semantic change is **+0.50 points [−0.73, +1.75]**, with three of five seed gains. Uncovered descriptor energy drops **4.58 points**, below the ten-point threshold. The affine comparison misses the accuracy and geometry gates. Semantic query and key SiLU reach **42.41%**, against **42.09%** for semantic affine. These are repeated-panel results. [Fixed input checks, paired refits, and development selections](../../scripts/replay_inputs/fewrel_role_transfer/semantic_query/README.md)

The permuted affine control reaches **44.07%** and the refitted constant **45.64%**, compared with **41.59%** for the original hashing. Development-scaled NLL is **0.62778** for the constant and **0.64963** for hashing. A constant leaves all local sentence context unchanged and has one-dimensional query support. The interpretation to test on another qualified source is whether the evidence-side features carry the transferable role information in this setting.

## LD10-E019 · Bound in-span error by the fit-query coefficients

For a projected test query represented as a combination of fit queries, use each coefficient to weight its measured fit-output perturbation. The sum plus the operator bound times the uncovered query norm bounds total first-layer change. The coefficient norm gives a common Cauchy bound. With orthonormal fit queries, coefficient norm equals projected query norm. In the checked example, the nearly collinear fit vectors $(1,\varepsilon)$ and $(1,-\varepsilon)$ change by magnitude $\varepsilon$ while the in-span test $(0,1)$ changes by one under a norm-one map. This distinguishes query coverage from conditioning. [Thirteen exact finite-dimensional Lean statements](../../scripts/replay_inputs/query_span_approximation/README.md)

## LD05/LD13-E097 · Remove only publisher gold evidence markers

Materialize 24 distinct eRST source items into **96** literal presentations and separate target slots. The source annotation provides generic discourse-marker categories with exact word coordinates. The earlier lexical-subtype gate returns zero. A separately locked gold-coordinate edit replaces only marked tokens in 17 source items, yielding **68** masked presentations and seven unchanged identity controls. Only five opposite-order pairs are maskable on both original sources, and none of those are evidence pairs. [Source and edit alignment](../../scripts/replay_inputs/erst_role_reader_source/README.md)

Seal marker-rule and lexical scores before using target slots. Fixed marker rules recover **3/12** literal pairs, all from condition. They recover **9/17** matched source items before masking and **0/17** after. Complete matched pair recovery changes **3/5 → 0/5**. Query-to-span BM25 abstains on all presentations. Oracle native-position rules recover half the individual items and zero strict pairs. All 28 presentations of the seven no-marker cases reproduce their scores. This test attributes the fixed rule's performance to the removed gold-marked words in the selected corpus. [Blind model-free diagnostic](../../scripts/replay_inputs/erst_blind_diagnostic/README.md)

## LD05/LD13-E098 · Remove spare capacity from the prefix branch

The first reuse path explicitly repeats stored keys and values across the suffix batch and uses the stock capacity increment. Instead, concatenate each suffix with a broadcast view of the exact prefix in one append with no spare capacity. The generated test reproduces all **3,643,392** BF16 cache elements and all **24** answer logits at three lengths. [Exact cache fixtures and implementation](../../scripts/replay_inputs/fewrel_native_prefix_lowcopy/README.md)

In a fresh 12-quartet natural timing study, every one of **864** logged A/B values per comparison matches the stock prefix and full batches bit for bit. The median paired incremental peak falls **40.65%** from the repeated-prefix baseline, with a **4.81%** paired time saving. Median measured peak is **452.53 → 268.59 MiB** and median time **181.91 → 174.86 ms**. Full-batch medians are **318.36 MiB** and **340.40 ms** on this panel. At 512 added generated tokens, one-shot still uses more memory than the padded full batch while running substantially faster. The memory crossover remains length-dependent. [Clean warmed timing and low-copy replay](../../scripts/replay_inputs/fewrel_native_prefix_lowcopy/README.md)

## LD10-E020 · Compute exact shared-prefix work and weighted break-even

For $B$ requests that share a $P$-token prefix, reusing it removes $(B-1)P(P+1)/2$ causal score cells and $(B-1)P$ per-token visits in the exact ragged accounting. The work in every genuine suffix is retained, including its interaction with the prefix. With fixed positive token and score-cell costs and fixed overhead, there is a smallest successful prefix and all larger prefixes satisfy the strict work comparison. The proof also verifies that one-shot cache concatenation and repeated ordered writes contain the same logical tokens under matched inputs and valid capacity. Physical allocator peaks and low-precision score equality require measurement. [Sixteen Lean statements and timing scope](../../scripts/replay_inputs/shared_prefix_work/README.md)

## LD05/LD13-E099 · Qualify matched voice and exact clause transformations

The EWT release exposes annotated basic dependencies and labels the underlying text rights as mixed. The audit stops before opening its training body. The exact GUM source uses **59** separately licensed author training documents, disjoint from all 47 considered for eRST. In 2,881 sentences it finds **935** candidate active constructions and **47** explicit by-passives. Maximum disjoint capacity is **eight** same-genre pairs, **eleven** pooled, and **one** after requiring equal coarse noun types and excluding pronouns. The natural gate requires 12 same-genre pairs. [Official source and exact capacity](../../scripts/replay_inputs/english_voice_source/README.md)

A separate controlled experiment excludes the 26-document union of the archived native witnesses. The remaining 33 articles supply **14** witnessed passives, yet none supplies the complete finite past active grammar with the required exact argument pattern. Of the six late exclusions, two lack a contiguous subject–verb–object core. Four have outside material attached to an admitted argument, so dropping it would change that argument. Generated positive and negative fixtures verify the exact transformation when its source hypotheses hold. No natural clause was transformed. [Controlled grammar and empty source receipt](../../scripts/replay_inputs/english_voice_controlled_source/README.md)

## LD05/LD13-E100 · Use explicit role phrasing with a frozen larger reader

Pin original BF16 SmolLM3-3B, then use its official chat template with thinking disabled and score the same literal one-token A/B choices. No fitting occurs. On the fixed ten generated pairs, generic, explicit role and complete assignment give **0/10**, **10/10** and **6/10**, clearing the registered capability gate. This gate qualifies the frozen reader. Model scale, architecture, pretraining and template differ from the SmolLM2 check. [Model pins, protocol and fixed outputs](../../scripts/replay_inputs/fewrel_smollm3_role_replication/README.md)

Open 64 new natural opposite-order pairs, 16 per family, after the generated gate. In the primary creation, institution and place families, generic gives **0/48**, explicit role **31/48** and complete assignment **21/48**, using four aligned views per source. The explicit-vs-generic paired gap is **+64.58 points [52.08, 77.08]** conditional on the three fixed families. Explicit gives **15/16**, **8/16** and **8/16** by family and **12/16** in secondary kinship. Requiring each individual view correct leaves **0/48** generic and explicit, and **5/48** assignment. The within-reader intervention improves pooled decisions. Single-view generalization and any architectural advantage remain open. [Sealed natural aggregate](../../results/general_benchmarks_evidence_loss/ld-fewrel-smollm3-role-natural.json)

## LD05/LD13-E101 · Check two-view reductions on sealed reader outputs

Compare all six two-view averages with the adjacent four-view reference on the same larger-reader scores. For explicit role phrasing, opposing roles with the earlier physical span listed second give **30/48** against **31/48** with four. The paired gap is **−2.08 points [−16.67, +12.50]**. No explicit two-view option clears the registered five-point lower bound. The retrospective subset uses logits from the existing four-view forward, and an independent real batch-size test has separate eligibility. [View protocol and aggregate](../../results/general_benchmarks_evidence_loss/ld-fewrel-smollm3-role-views.json)

## LD09/LD12-E102 · Verify recorded alias ownership from pinned Wikidata revisions

Resolve **16** exact titles in five fixed rosters, with **29/32** cutoff slots containing publisher metadata. One Action API serialization differs from the nominal content digest. Switch to agreement between the exact revision in the Action API and revision-keyed EntityData, preserving the SHA1 metadata, timestamps, and separate response digests. The English label and alias projections agree on all **28** selected snapshots. None of the **three** complete primary rosters meets the strict one-to-two change and disjoint stable-control gate. [Source records and offline count verification](../../scripts/replay_inputs/wikidata_recorded_alias_ownership/README.md#five-original-identity-groups)

A separate chronology check uses the public parent-zero revision and bounded public history logs to qualify three earlier slots as before first recorded revision. In the X roster the apparent one-to-two change on an incomplete roster becomes **one-to-three** when the additional pinned late entity is included. A disjoint stable singleton is present. This sensitivity leaves the original decision intact and measures recorded source states at the chosen cutoffs. [Exact count transitions](../../scripts/replay_inputs/wikidata_recorded_alias_ownership/audited-v1/owner-growth-counts.json)

## LD09/LD12-E103 · Qualify an independent film title history pilot

Freeze five film groups and 15 exact title mappings disjoint from the first roster, with fixed cutoffs in 2014 and 2024. Compare **20** verified dual snapshots across four complete groups. In each of the four, one shared English title goes from one to two recorded owners, retains the old owner and has a disjoint stable singleton control. Canonical English labels alone give the same qualifying count. The fifth group stays unresolved and has no opened historical body in this experiment. Four groups clear the two-group floor for a small typed chronological replay. The measured scope is English Wikidata membership inside each roster. Natural untyped requests and global alias completeness are still open. [Frozen protocol and qualification](../../scripts/replay_inputs/wikidata_recorded_alias_ownership/README.md#independent-film-title-groups)

## LD05/LD13-E104 · Separate bitwise from decision-level prefill crossover

In the frozen eight-cell generated prefix study, **1,089,536** audited BF16 cache values are exact while only **40/72** answer logits match full padded prefill. All A/B decisions and ties agree. The raw-logit admission gate stops timing. A three-way check confirms **72/72** matching logits between stock prefix reuse and one-shot append in both runs. Full padded prefill again matches **40/72** in each run. This localizes the observed differences to the full-versus-prefix comparison. [Bitwise admission](../../scripts/replay_inputs/fewrel_native_prefix_crossover/README.md) · [Three-way replay](../../scripts/replay_inputs/fewrel_native_prefix_localize/README.md)

A separate fresh six-cell generated comparison registers decision parity, wall time and peak memory. The one-shot route preserves all **168** timed choices and ties while **126/336** individual answer logits change. Three of six cells pass both timing and peak rules. At batch four and width 384, a 75% prefix uses **0.517×** elapsed and **1.078×** peak versus padded prefill. At batch eight and width 640, the 75% prefix uses **0.344×** elapsed and **2.311×** peak, which misses the memory gate. This is a shape-specific comparison for generated prompts on one M5. The broad crossover gate misses. [Synchronized wall time and peak by cell](../../scripts/replay_inputs/fewrel_native_prefix_choice_timing/README.md)

## LD10-E021 · Verify what unresolved ownership allows

Lean treats every completion between the definite owner set and the union with admissible unresolved owners as feasible. A guaranteed absence needs an empty upper set, a guaranteed specific singleton needs that owner definite and no unknowns, and a guaranteed collision needs at least two definite owners. If a later owner was an admissible unresolved member earlier, the same observations can support an actual addition and an already-present alternative. This is exact finite reasoning relative to the declared source roster. [Twenty Lean statements and compiler audit](../../scripts/replay_inputs/temporal_partial_ownership/README.md)

## LD10-E022 · Verify the effect of dropping two role and layout views

Split four orientation-aligned margins into the mean, two main effects, and their interaction. Lean verifies that the two diagonal averages remove both main effects and retain the interaction with opposite signs. Both diagonals preserve a strictly positive full mean exactly when the interaction magnitude is smaller than that mean. A one-axis mirror retains its other main effect. An unrestricted quartet has indistinguishable observations with opposite full means for any fixed pair, even if the second cell is picked deterministically from the first margin alone. [Eleven Lean statements and compiler audit](../../scripts/replay_inputs/role_layout_pooling/README.md)

## LD05/LD13-E105 · Separate voice conditioning from key-conditioned noise rejection

A generated fixture crosses active and explicit by-passive forms, complementary roles, candidate layouts, two lengths and neutral versus reversed-role filler. Across **176** base events, a separate text parser recovers **5,632/5,632** labels and rejects four malformed controls. Train, development and transfer hold different names, verb forms and outer templates. The grammar and coarse operator features are fixed across splits. [Generated source and independent oracle](../../scripts/replay_inputs/generated_voice_binding/README.md)

Fit a matched Q/K activation factorial with **384** parameters, **32,768** row exposures and five paired seeds for each of the full and externally marked views. The full both-SiLU arm solves **48/48** complete long conflicting units per seed versus **0/48** affine, **+100 points [100, 100]** in conditional unit and verb-cluster resampling. Key-only SiLU solves the neutral panels and misses all strict conflicting units. On the externally marked record it solves all four conditions. Query-only SiLU and the fixed-order baseline miss every strict panel. The order baseline has 50% individual row accuracy. [Matched fits and raw metric definitions](../../scripts/replay_inputs/generated_voice_matched_pilot/README.md)

The representation supplies printed event-key equality and shares the voice cues between two candidate records. An affine key projection cancels those shared cues when subtracting candidates. An affine query also lacks a key-dependent role slope in the additive full-view score. This is a controlled feature integration result. Transfer of the frozen operators to other noise structures and recovery of the supplied features from native text need separate experiments.

## LD09/LD12-E106 · Execute exact typed film-title changes at two dates

Compare a chronological typed alias index with a separate direct scan of the two verified captures. It matches **18/18** owner sets. All **four** changing aliases and **four** stable controls agree on both dates. Action accuracy is **12/12** known, **4/4** ambiguous and **2/2** on the two reads of a separate foreign-title control. Its stable owner is verified in its own group and is outside the destination scope. All **12/12** true singleton identities agree. The chronological index accepts only the recorded state available at each replay tick. Evaluator construction uses both captures to identify changes and stable controls.

Freezing the early or late snapshot and retaining only the last writer each solves **4/8** endpoints and **0/4** paired changes. The early and last-writer controls miss all four ambiguous outcomes. The late comparator deliberately uses future data and misses all four earlier unique owners. Within-tick update order preserves the typed outputs in all **18** reads. The test measures exact replay on two observed captures with supplied scoped addresses. It supplies neither intermediate dates nor untyped route accuracy. [Frozen typed replay and verifier](../../scripts/replay_inputs/wikidata_typed_film_replay/README.md)

## LD10-E023 · Certify conditional acceptance from two views

Let the reference aligned margin be $s$, the initial margin $m$, and a valid bound on their difference $q$. Lean verifies that $|m|>q$ ensures the same strict sign whenever $|s-m|≤q$. At equality an admissible reference can tie. For each source pair, the maximum discrepancy covers both decisions. An independently correct fallback also preserves both labels and paired exact match. Two separately evaluated BF16 batches can have different scores from the four-view batch, so a staged fallback requires an independent numerical check.

For $n+1$ pairs, taking the maximum over the other $n$ bounds all but at most one held-out discrepancy. With a safe fallback the deterministic count yields a marginal disagreement bound of $1/(n+1)$ under uniform holdout assignment or exchangeability within a family. [Seventeen Lean statements and scope](../../scripts/replay_inputs/adaptive_two_view_certificate/README.md)

## LD10-E024 · Separate address contrast from shared filler

In the generated voice feature map, subtracting affine candidate scores cancels their shared voice indicators. With a fixed affine role slope, a coordinatewise zero sum of target and reversed-filler differences forces zero role contrast, at any projection width. Explicit multiplication combines signed voice with candidate order and zeros out nonmatching keys.

When two valid keys point to opposite candidate differences, Lean proves that changing the requested key changes the score by the address contrast alone. For opposite outcomes to both be correct, half that contrast must exceed the absolute score from unchanged fillers. This describes the measured signed contributions in the generated scaffold. With exact masking the signs can remain correct at any length even while mean normalization shrinks their margins. [Sixteen Lean statements and compiler audit](../../scripts/replay_inputs/supplied_event_voice_binding/README.md)

## LD05/LD13-E107 · Verify that predictions follow a changed valid event key

Hold the generated evidence text, role request and candidate order fixed. Change only the visible query key to another valid record that reverses the two named participants' roles. The five frozen full-view both-SiLU seeds go from **192/192** correct to **0/192** per seed, with **zero** decisions flipping. Restrict the same frozen head to its uniquely addressed record and all **192/192** decisions flip correctly. The original reference condition still solves all tested positions and up to 32 reversed-role fillers across the full range of voice mixtures. This isolates a failure of address following that the previous noise test allowed. [Sealed generated address-swap replay](../../scripts/replay_inputs/generated_voice_frozen_stress/README.md)

Separately override the original reader's rejection of unsupported records to test its permissive pooled score. The permissive head answers all **960** invalid views per seed at a margin of at least $\log(9)$. A visible uniqueness and candidate-membership guard abstains on all 960. Atomic candidate scores range from **+13.381 to +28.651** against a record's own opposite at a match, and **−38.463 to −11.577** at a nonmatch. Reversed-role fillers therefore reinforce the canonical answer. Summing these votes reconstructs the observed pooled score to within **3.82 × 10⁻⁶**. Candidate-swap antisymmetry holds throughout and provides no protection against this shortcut. [Signed contribution check and aggregate](../../scripts/replay_inputs/generated_voice_frozen_stress/aggregate.json) · [Plot of paired accuracy and atomic scores](../demo/media/binding-valid-key-swap.png)

## LD05/LD13-E108 · Qualify same-type natural role witnesses in DocRED

Verify the author's standalone training annotations and relation glossary through two separately pinned source routes. Match each relation only within the same publisher endpoint type and require both endpoint spans in one nominated evidence sentence. The globally disjoint construction yields **24** kinship, **24** geographic containment and **four** organization-control opposite-order pairs, with aggregate family ceilings **25**, **47** and **5**. All **104** witnesses use distinct source articles and checked endpoint and sentence fingerprints. Screen the visible aliases and sentences against the full FewRel training corpus. Global cross-corpus entity identity remains unresolved because DocRED uses article-local cluster indices.

The exact equal-width sensitivity yields **13**, **11** and **zero** pairs. Organization control has a zero upper bound under that stricter rule. The structural census measures publisher-annotated sentence membership. It requires an independent sentence-level direction check before frozen reader scoring. [Original release and count audit](../../scripts/replay_inputs/docred_train_role_source/README.md)

Two separately blinded assistant passes examine the same **40** single-sentence witnesses, with names masked and options independently randomized. They jointly confirm both explicit publisher directions in **3/8** kinship, **1/8** containment and **0/4** organization pairs. Canonical direction agrees on **35/40** sentences, and both reviewers confirm **17/40** explicit publisher directions. The four-pair floor per family misses. Proceed with a separately frozen multi-sentence source screen. [Sealed semantic qualification](../../scripts/replay_inputs/docred_single_sentence_review/README.md)

## LD10-E025 · Verify the loss on balanced address swaps

Hold the generated context, role and layout fixed. With opposite correct answers for two valid keys, write the raw scores as $c+\delta$ and $c-\delta$. The gold-aligned scores are $\delta+c$ and $\delta-c$. Lean checks that the mean logistic loss at a fixed half-gap $\delta$ uniquely minimizes at zero center $c$, and improves strictly with larger $\delta$ at a fixed center. A key-invariant score has $\delta=0$ and incurs at least $\log 2$, attaining the bound at a tie.

For both strict decisions, require $\delta>|c|$. A mean loss below $\log 2$ guarantees a positive contrast, and the checked example can still tie on one address. A loss below $(\log 2)/2$ guarantees both decisions. The result applies per paired update example in exact arithmetic. It leaves trained generalization and optimizer dynamics to the intervention. [Eleven statements and compiler audit](../../scripts/replay_inputs/balanced_address_loss/README.md)

## LD05/LD13-E109 · Test two-view retention with real inference batches

Reserve **96** disjoint natural calibration pairs, **288** fresh test pairs and **36** separate timing pairs after excluding 160 previously selected native pairs. Calibrate the largest initial-score error per family on the pairs without gold. Use the same frozen SmolLM3 and explicit role wording for every policy. The first two views ask both roles while placing the earlier mention second. Score the four-view reference in one actual BF16 batch and score the two stage batches independently.

The full reference recovers **163/288** exact pairs (**56.60%**). Fixed two gives **147/288** (**51.04%**), a paired **−5.56 points [−11.81, +0.69]** conditional on three fixed families. It agrees with the reference on **412/576** source decisions and misses its five-point paired lower bound. The adaptive rule early-accepts **71/576** sources. It preserves **576/576** reference decisions and **163/288** gold pair results. Its **6.16%** reduction in total views misses the **20%** floor. Neither policy qualifies for the reserved direct latency comparison.

The staged four-view calculation matches all **4,608/4,608** recorded A/B logit values from the four-view batch. Five test pairs exceed their calibration discrepancy threshold, and accepted early decisions still agree on every case. The exact bits describe the tested model, device, prompts and shapes. The calibration certificate only extends to settings with its own error assumptions; this study gives no serving speed result. [Independent locked selections, aggregate and latency eligibility](../../scripts/replay_inputs/fewrel_native_two_view/README.md)

## LD05/LD11/LD13-E110 · Train on balanced valid address swaps

Fit the same **384-parameter** both-SiLU head on two matched streams. Reuse the **384** context texts and **32,768** scheduled exposures per seed. Canonical supervision asks about two separately keyed records with the same answer. Balanced supervision changes half the printed query keys to a valid reversed-role record and uses its opposite answer. Voice, role, layout and answer-slot marginals, optimizer settings and initialization stay matched across arms. [Protocol and independent checkpoint replay](../../scripts/replay_inputs/generated_voice_balanced_address/README.md)

Balanced training solves **48/48** complete held-out groups in each of five seeds against **0/48** for canonical training, with finite-panel paired difference **+100 points [100, 100]**. The result transfers to all 12 registered valid panels, including 16- and 32-filler conditions and all tested voice mixtures. Every balanced seed reaches the development threshold by step 32. Nonmatching atomic role margins move from **−25.745 to −5.632** under canonical supervision to **−1.877 to +0.554** under balanced supervision. Matching-record margins are **+87.287 to +111.492** after balancing.

The balanced unmasked score answers all invalid inputs. A separate exact structural guard abstains on **3,840/3,840** invalid rows and retains all **9,216** valid ones. This tests whether a learned head follows supplied key equality in a controlled grammar. Transfer to natural mention extraction and untyped requests is still open. [Valid-key recovery and invalid-key abstention](../../scripts/replay_inputs/generated_voice_balanced_address/aggregate.json)

## LD05/LD13-E111 · Separate sentence evidence from marked names in FewRel

On **72** fresh pairs at four views, frozen SmolLM3 recovers **37/72** with intact input, **24/72** after replacing the two marked names with the same neutral token, and **43/72** with the original names and relation request but no sentence text. Intact minus names-only is **−8.33 points [−22.22, +5.56]**. The registered context-use gate misses. Anonymized minus intact is **−18.06 [−30.56, −5.56]**, passing the registered marked-name dependence test. Every native source was selected independently of the earlier prompt and calibration panels.

These controls change name availability and sentence availability, with corresponding changes in token length. The names-only result may reflect lexical associations, recognition of entities or other model information. Exact recovery on the original natural prompt alone does not identify how the reader used the sentence. [Frozen prompts and paired result](../../scripts/replay_inputs/fewrel_smollm3_context_control/README.md)

## LD05/LD13-E112 · Qualify exactly two nominated DocRED evidence sentences

Exclude the first DocRED roster and screen the same fixed property families at a two-sentence boundary. The independently replayed structural result finds **13** kinship, **38** geography and **one** organization-control pair, and the organization upper bound is one. The three-family gate misses. [Frozen source and counts](../../scripts/replay_inputs/docred_two_sentence_source/README.md)

A separately prespecified two-family source screen requires that the two marked endpoints be in different evidence sentences. Eight fixed pairs per family go to separate blinded assistant reviewers with independent layouts. Both reviewers jointly confirm **2/8** kinship and **1/8** containment complete pairs, below the floor of four in each family. They agree on **30/32** directions and explicitly confirm **11/32** publisher directions. The review tests the displayed two-sentence evidence; the native model study stays sealed. [Two-family protocol and readout](../../scripts/replay_inputs/docred_two_sentence_review/README.md)

## LD05/LD13-E113 · Predict learned distraction failures without refitting

Measure one matched and one unmatched record's score across seed, role, voice and alignment. Predict the count at which repetition of an adverse unmatched record reverses the signed sum. Of **80** strata, **40** have finite crossings and **10** occur by 256 unmatched records. A separately sealed forward replay confirms all ten predicted boundaries in both candidate layouts. Signs and nominal confidence threshold decisions match the analytical readout on all **1,000** audited outputs. Maximum score discrepancy is **1.53 × 10⁻⁵**.

On the fixed count grid, all 160 choices remain correct at 48 fillers, while **124/160** drop below the nominal log-odds threshold. At 64 and 128 fillers the raw head errs **4/160** times, and at 256 it errs **20/160**. Exact masking preserves all tested choices. Multiple agreeing records with the same forbidden key can remain high-confidence before the independent validity guard. The repeat construction fixes per-record contributions and uses supplied keys. [Prospective onset table and no-refit replay](../../scripts/replay_inputs/generated_voice_atomic_extrapolation/README.md)

## LD05/LD11-E114 · Measure the amount of paired address supervision

Train five matched seeds at each of five fractions of selected base units. All **25** fits use the same **384** parameters, model initializations, contexts, row schedules and exposure count. Change one of the two valid query references in selected units, retaining global slot, role and voice balance. Select checkpoint age on separate development units.

Pairing **6/48** base units changes **6.25%** of exposures and reaches all five seeds' strict valid-key accuracy at four and eight fillers. At length 32 with all-passive distractors it gives **40% [0, 80]**, with seed results from 0% to 100%. Pairing **12/48** units changes **12.5%** of exposures and is the smallest tested fraction with exact recovery on all 12 valid panels in all five seeds. The finite generated benchmark supplies exact key equality. Every raw dose still responds to malformed references, and the separate validity guard abstains on **3,840/3,840** invalid rows. [Matched dose design, thresholds and outcomes](../../scripts/replay_inputs/generated_voice_address_dose/README.md)

## LD00/LD01/LD05-E115 · Test normalized and nonlinear contextual projections

Reuse the existing decoder block projections inside one causal SDPA wrapper. In FP64 the stock-versus-wrapper logits and gradients agree to at most **7.11 × 10⁻¹⁵** in the fixture. Causal-prefix behavior passes for all seven arms. Contextual activation leaves the bank route implementation fixed. Match parameters and initialization inside each bank stratum, then fit **21** seed–arm combinations for **1,024** updates on identical mixed-task labels. Seal all **105** checkpoints before evaluating fresh width-48 and width-80 episodes.

On width-80 associative recall, query-only SiLU gives **23.11%** versus **23.05%** in either bank stratum, **+0.07 points [−2.54, +2.60]**, with one favorable seed. The two strata agree on all **1,536** correctness flags for each matched contextual treatment, although losses and learned bank gates differ. The registered controller promotion gate misses. Width-48 delayed copy gains about **4.3 points** with query-only SiLU in both strata and falls below **0.6 points** at width 80. Copy is a secondary diagnostic. Report fit time under measured concurrent host load as descriptive. [Operator fixture, 21 fit seals and held-out aggregate](../../scripts/replay_inputs/contextual_qk_geometry/README.md)

## LD05/LD13-E116 · Compare native sentence dependence on HPG Llama

On the registered BF16 Llama 3 8B Instruct, the generated exact-pair canary gives **0/10** generic, **10/10** explicit role and **7/10** assignment. The explicit arm passes. On the same **72** FewRel pairs and user text as E111, Llama solves **58/72** intact, **45/72** anonymized and **44/72** names-only. The intact-minus-names paired improvement is **+19.44 points [9.72, 29.17]** and passes the registered context-use gate.

The retrospective paired difference in the two readers' context effects is **+27.78 points [11.11, 44.44]** conditional on three fixed families, with institution relations contributing the largest gain. Both readers lose 13 pairs under name masking. The model, tokenizer, chat template and runtime differ across readers. The evidence supports a difference in reader behavior on matched text. HiPerGator job **53698671** completes on one Joel Harley RTX PRO 6000 in **57 seconds** including startup. [Canary, frozen outcomes and on-cluster paired readback](../../scripts/replay_inputs/fewrel_llama_context_hpg/README.md)

## LD10-E026 · Verify the repeated-distractor decision and confidence bounds

With matched contribution $A$, fixed unmatched contribution $B<0$, and $n$ identical fillers, the pooled sign is positive exactly while $n<A/(-B)$. The mean drops below a positive threshold $t$ at $n>(A-t)/(t-B)$ when $B<t<A$. This threshold occurs before sign reversal. If unmatched contributions can vary but are all bounded below by $B$, repeating $B$ attains the worst-case sum. An independent replay checks these scalar conditions on learned scores and measures finite-precision error. [Nine Lean statements and compiler audit](../../scripts/replay_inputs/repeated_distractor_margin/README.md)

## LD05/LD13-E117 · Reuse the full four-view prefix without discarding evidence

On **36** independent natural SmolLM3 quartets, retain all four views and compare full padded scoring, repeated prefix storage, and a one-shot active-length append. The prompts are **163–229** tokens, with median shared fraction **83.4%**. Include prompt building, tokenization, cache construction and synchronized scoring. All **864/864** timed A/B logits per comparator match, as do all warmup logits.

Against full batching, the one-shot route takes **0.455×** paired median elapsed time and **0.420×** median incremental peak. Absolute medians are **1,064.70 → 466.93 ms** and **444.39 → 186.56 MiB**. Compared with repeated prefix storage, the paired elapsed ratio is **1.004×** and peak **0.731×**. The generated shape audit matches all **2,344,960** logical K/V elements and stock-to-one-shot A/B logits. Full padding versus cached reuse matches **51/64** generated A/B logits and every decision or tie. Keep the exact natural result scoped to the tested prompt sizes, device and checkpoint. [Measured table, input reconstruction and verification](../../scripts/replay_inputs/fewrel_smollm3_shared_prefix/README.md)

## LD04/LD05-E118 · Separate absolute position from width at fixed weights

On **1,024** fresh generated delayed-copy episodes, use the same final parameter states and learned bank paths. Compare full width 80 and a matched width-48 tail at native or shifted positions. The exact same width-80 tokens, delay, masks and answer event yield a T4-minus-dot effect of **−0.78 points** at native positions and **+8.40** after shifting every position by −32. The restoration is **+9.18 points [4.66, 14.19]** and positive across all three seeds. Narrowing the native context to 48 with the matched event gives **+8.07**. The aligned-wide versus native-short effect gap is **−0.33 [−2.61, +1.89]** points.

All **168,000** phase-zero logits in an independent generated fixture match bit for bit. The shifted-wide marker moves as well and early positions can become negative. The result identifies a global input-phase effect on fixed generated copy episodes. The query, target event and remaining context effects require separate interventions. [Frozen protocol, numerical replay and exact test](../../scripts/replay_inputs/contextual_qk_delayed_copy_phase/README.md)

## LD10-E027 · Verify when additive positional shifts preserve scores

For any bilinear score on additive content and position, Lean expands the change under a common position transformation. When the pure-position term stays fixed, the score change is exactly the sum of two content–position terms. A common sine/cosine shift preserves the pure positional dot product, but the checked example moves the total score from 2 to 1. Coordinate SiLU fails to commute with sign inversion at any nonzero input. These six declarations concern the named exact-real operations. [Proof and compiler audit](../../scripts/replay_inputs/additive_position_phase/README.md)

## LD05/LD13-E119 · Qualify SemEval-2010 for a native directional transfer check

Freeze **48** opposite-direction pairs, 12 each from Cause–Effect, Instrument–Agency, Component–Whole and Message–Topic, within the original SemEval training release. Each source uses its own observable lexical or near-duplicate component. The exact pair capacities are **45/12/52/22**, independently verified by exhaustive duplicate checking and a matching optimization. Exclude the 891 reused examples and 33 mixed-relation components containing 2,221 candidates. The release lacks original document IDs. The frozen decoder comparison measures strict role accuracy with the relation supplied. Official test examples and keys remain unopened. [Source qualification and replay](../../scripts/replay_inputs/semeval_native_role_capacity/README.md) · [Four-view panel admission](../../scripts/replay_inputs/semeval_native_role_reader/README.md)

## LD04/LD05-E120 · Localize phase dependence on fresh copy episodes

Give each of four token groups its own −32 shift indicator. With the width-80 input, weights, event, delay and causal mask fixed, score all **16** conditions on **1,024** fresh episodes across the same three paired checkpoint seeds. The full shift restores **11.56 points [9.77, 13.41]** of the SiLU-over-dot advantage. Moving only the requested event restores **6.97** points with simultaneous lower bound **4.59**. Query alone gives **0.00**. Removing the event from the full shift costs **9.86** points and removing the remaining prior positions costs **4.30**. Both pass the simultaneous omission rule. The sole proper subset satisfying full-shift noninferiority leaves only the task marker unmoved.

The intervention locates the event from the final delay code. Partial changes can produce repeated or nonmonotone positional indices. These observations concern the location of token-level input changes and motivate a common-shift-invariant operator test. The fixture verifies **268,800** endpoint logits and **216** causal mask comparisons exactly. [Protocol, outcomes and replay](../../scripts/replay_inputs/contextual_qk_delayed_copy_localization/README.md)

## LD10-E028 · Verify isolation under an all-layer key mask

For a visible readout, close the set of visible indices under each layer’s permitted input dependencies. Lean proves that arbitrary changes to hidden input states then leave every visible state equal throughout the stack. A fixed attention-key mask has this closure when all cross-token paths respect it and all other paths are pointwise. A two-layer relay example shows how earlier unmasked mixing can carry hidden information through a visible key. The result depends on operator locality and fixed positions and masks. [Source, six declarations and compiler audit](../../scripts/replay_inputs/masked_key_isolation/README.md)

## LD05/LD13-E121 · Check disjoint SemEval capacity for matched readout training

After reserving the **96** lexical components in the held-out reader panel, each family needs 20 fit and eight development components in each direction. The exact maxima are **36/0/44/11** for Cause–Effect, Instrument–Agency, Component–Whole and Message–Topic. A separate integer program reproduces each bound. The four-family gate misses, so no additional fit or development records are materialized and no matched readout is trained. [Count-only replay](../../scripts/replay_inputs/semeval_matched_readout_capacity/README.md)

## LD10-E029 · Verify common-shift invariance for nonlinear rotary scores

Apply coordinate SiLU to fixed projected content and then rotate each two-dimensional query and key block. Lean checks that a common change of position preserves the dot score across a finite collection of blocks with arbitrary fixed frequencies. Reversing the operator order can break the property. For both content vectors equal to $(1,1)$, the common shift from zero to $\pi$ drops the still-positive post-SiLU score by $2(e-1)/(e+1)$. A radial scalar gate of the form $g(\lVert x\rVert^2)x$ commutes with rotation and yields a content-scaled relative-phase score. These exact-real statements concern the score operator and fixed content. [Twelve Lean declarations and compiler audit](../../scripts/replay_inputs/rotary_silu_order/README.md)

## LD05/LD12-E122 · Qualify natural outcomes that change with the exact record key

Freeze **48** winner-changing doubleheaders and **32** matched stable controls across four fixed Retrosheet seasons. Each pair of games uses the same home and away team, venue and date. Slot one versus two identifies the game. Each year supplies 12 reversals with at least four per league and eight stable controls. All **80** unordered team-pair and date/venue groups are distinct. Two independent inning-sum parsers reproduce the original final-score signs of all **938** eligible games. Compact and explicit graph solvers verify source capacity before reader scoring.

Natural game records supply outcomes and an exact typed key. They do not establish the historical publication clock. The next experiment holds the text and named teams fixed while varying only the typed game query. [Pinned source, exact Retrosheet credit and count-only replay](../../scripts/replay_inputs/retrosheet_same_identity_reversal/README.md) · [Three-way guard and valid A/B panel](../../scripts/replay_inputs/retrosheet_same_identity_reader/README.md)

## LD04/LD05-E123 · Separate shift invariance from unseen delay composition

Fit six matched **63,248**-parameter bank-free models with identical tensors at initialization, examples, and update schedules. Both treatments apply the same coordinate SiLU to Q and K. Move position from the input sinusoid to a rotary transform after SiLU. Train at width 48 and offset zero on 24 of 32 two-token codes. All component token identities occur in training. Seal **30** checkpoints before opening the test.

At width 80 on eight novel combinations and the two unseen offsets, rotary reaches **12.60%** versus additive **14.29%**, a difference of **−1.69 points [−3.73, +0.34]**, with zero favorable seeds. Short-known noninferiority also misses. At width 80 on known combinations, rotary gets **38.98%** at all three offsets versus **12.85–13.57%** additive. Across **913,920** FP32 logit comparisons, rotary shift differences are at most **4.32 × 10⁻⁵** and no answer flips. The positive numerical result and known-code length gain leave the novel-code claim unsupported. Per-fit median process time is **14.34 → 20.85 s** with the extra rotation operations under the recorded CPU load. [Matched fits, gates and replay](../../scripts/replay_inputs/contextual_qk_rotary_copy_transfer/README.md)

## LD10-E030 · Verify exact typed addressing and softmax limits

With target address $t$, integer key $k$, and one rotary pair, score $\cos(\omega(k-t))$. A common position shift cancels. In the interval where all absolute phases stay at most $\pi$, the correct key scores 1 and every different key scores at most $\cos(\omega)$. An adjacent key attains the gap $1-\cos(\omega)$. The target softmax weight at inverse temperature $\beta$ lies between $1/(1+m e^{-\beta(1-\cos\omega)})$ and $1/(1+e^{-\beta(1-\cos\omega)})$ when $m$ distractors include a neighbor. The unique top-one read can therefore coexist with a diffuse soft read at ordinary temperature. A full-turn phase example ties adjacent keys. [Ten Lean declarations and working numerical examples](../../scripts/replay_inputs/rotary_typed_address/README.md)

## LD05/LD13-E124 · Check frozen role readers on an independent native corpus

On the same **48** SemEval pairs, Llama gets **28/48** intact, **22/48** span-masked and **21/48** mentions-only. Its context effect is **+14.58 points [2.08, 29.17]** and passes the registered gate. SmolLM3 gets **16/48**, **11/48** and **10/48**, with context effect **+12.50 [0.00, 25.00]** points. It misses the intact floor and strictly positive interval rule. Both readers lose cases after masking marked spans. The relation remains supplied and the comparison uses the original training release under distinct lexical components.

The Llama comparison ran on one Joel Harley RTX PRO 6000. Job **53701513** completed in **1:02**. The model/runtime contrast is descriptive across devices. [Frozen trial, intervals and verified aggregate](../../scripts/replay_inputs/semeval_frozen_reader_comparison/README.md)

## LD05/LD13-E125 · Measure four-view prompt sharing on NVIDIA Llama

On **36** independent natural FewRel quartets, compare full padding, standard repeated prefix, and expanded prefix with a single append. Include prompt construction, tokenization, cache work, and synchronized score timing. Longest prompts contain **114–163** tokens. Expand versus full takes **0.897× [0.894, 0.952]** paired elapsed time and **1.474× [1.365, 1.514]** paired incremental peak. Absolute medians are **43.77 → 39.22 ms** and **61.32 → 100.66 MiB**.

Both cached arms match **336/864** full A/B bits and preserve the pooled decision or tie on all 108 timed quartets. Eighteen view-level decisions or ties change. Expand versus repeat matches all **864/864** timed bits, takes **0.994×** paired time and has the same median peak ratio. Four generated shapes verify **244,842,496** exact cache elements between the two cached arms. Full bit parity fails. The Apple and NVIDIA trials differ in model, runtime, range, and device. Joel Harley job **53701523** completed on one RTX PRO 6000 in **1:10**. [Per-route metrics, generated fidelity and scheduler receipt](../../scripts/replay_inputs/fewrel_llama_shared_prefix_hpg/README.md)

## LD04/LD05-E126 · Look for repeatable wrong-lag reads on unseen codes

Cross all 32 delay codes on each of two disjoint pools of **512** generated width-48 token bodies with six fixed additive and rotary checkpoints. Calibration freezes lag rivals for confirmation. The rotary known-lag validation contrast is **+6.03 points [−0.05, +16.18]**, which misses the required lower bound. The additive arm also misses its known qualification. Neither registered novel-lag diagnosis is admitted.

Descriptively, the rotary wrong known lag has **+21.67 points [16.98, 30.09]** of token probability over the true novel lag, while the novel lag itself is **+0.16 [−0.24, +0.54]** above the uniform reference. Every one of **48/48** per-seed/code rival choices across both arms shares the low digit. This pattern motivates a prospective terminal-position-by-digit-order test. [Registered gates, descriptives and independent replay](../../scripts/replay_inputs/contextual_copy_delay_address/README.md)

## LD04/LD05-E127 · Infer a compositional address from copy answers under controlled noise

Supply only known code identities, context symbols, and possibly corrupted answer symbols. Estimate the lag of an observed code by the candidate position that most often matches its answer. For a held code, take the median over its 12 complete three-corner rectangles. At the registered **16** observations per known code and **15%** independent wrong-label probability, the structured estimator identifies all eight unseen addresses in **256/256** streams. The fixed common categorical fallback succeeds in **0/256**, consistent with its shared address. Exact binomial lower bound on the structured success rate is **98.57%**. At four observations, the median succeeds in **135/256** and the additive least-squares comparison in **18/256**.

All arms use the same training answers and fresh held-out contexts. The structured estimator uses the problem's additive address form. It receives no numerical delay labels during fitting. Shifting absolute coordinates by +193 and −241 preserves every derived read. [Replay, full noise and exposure grid](../../scripts/replay_inputs/generated_delay_completion/README.md)

## LD10-E031 · Verify when delay supervision determines missing digit pairs

On any additive table, three corners fix the fourth. Lean verifies a complete observed rectangle for each held pair in the four-by-eight code. An unrestricted table can change a held cell without changing any observed value. When each observed corner has error at most $\epsilon$, the absolute bound is $3\epsilon$ and is attained. The result assumes observed numerical values and the additive model class. [Seven declarations and axiom audit](../../scripts/replay_inputs/delay_completion_lean/README.md)

## LD05/LD13-E128 · Hide unmarked sentence keys at fixed token positions

On the frozen SemEval panel, preserve every token ID and position and both span identities. Give both Llama arms the same explicit causal mask format, then block keys whose tokenizer positions lie wholly within unmarked sentence regions. Complete direction-pair exactness falls from **28/48** to **14/48**. The drop is **29.17 points [16.67, 41.67]** and passes the registered gate. Pooled source exactness changes from **79.17% to 64.58%** and binary NLL from **0.70367 to 0.90547**.

The ordinary explicit path matches stock logits **768/768**. Changing every hidden input ID under the fixed hidden mask leaves all **768/768** masked logits unchanged. Boundary-crossing tokens remain visible. On one RTX PRO 6000, Joel Harley job **53705373** completed in **54 seconds**. [Scope, model audit and replay](../../scripts/replay_inputs/semeval_fixed_token_attention_access/README.md)

## LD08-E008 · Compare local query direction with exact edited-state paths

On **384** fresh confirmatory canvases, the rotary decoder reads known delays at **42.88%** and novel delays at **12.67%**, difference **+30.21 points [20.83, 40.71]**. Cross a native target edit and matched adjacent sham in both query contexts. The known-minus-novel difference in target selectivity is **+1.9686 logits [1.4001, 2.9247]**.

An equal-norm, signed query-only intervention after the first block gives a structured-minus-random result of **−0.003249 logits [−0.005891, −0.001133]**. The registered gate misses. Neither the fixed-recipient donor contrast nor fixed-donor recipient contrast clears its directional criterion. On the exact replay subset, a full edited-state patch gives **+2.089** logits for known codes, with positive effects from both query-only and prefix-only patches. The full-state novel effect is **+0.0415**. The actual known edit has larger query-state displacement. These outcomes support a gap in realized paths and leave local normalized attribution unresolved. [Fixed probe, confirmed edits and retry audit](../../scripts/replay_inputs/rotary_copy_geometry/README.md)

## LD01/LD07-E129 · Test a width schedule within a factored soft address reader

Across **96** paired generated streams, hold initialization, exposures, the **11** address parameters, and **1,024** optimizer steps fixed. Train from symbol answers with 15% wrong labels. Start broad and then sharpen the candidate weighting. The scheduled arm finds all eight novel addresses in **37/96**, versus **0/96** at either fixed width. The primary gain is **+38.54 points [29.17, 48.96]**, with **84.42%** known exact addresses. The direct three-corner estimate solves **96/96** with the same exposures. The study concerns one factored query-to-address module. [Center and trajectory readouts](../../scripts/replay_inputs/factored_address_soft_optimization/README.md)

## LD10-E032 · Verify how wrong labels affect a weighted address read

If an observed answer matches the true location with probability $1-\eta$ and each distractor with $u$, a normalized position weight $w$ on the target gives expected observed-answer mass $u+(1-\eta-u)w$. The weight increases expected mass exactly when $1-\eta>u$. With symmetric candidate pairs around the target, each contributes $b(e^{a s}+e^{-a s})$ to the recovered softmax denominator. Lean verifies the denominator's minimum at zero shift, strict when a positive pair has nonzero slope. The result assumes the stated match rates and geometry. [Ten declarations and audit](../../scripts/replay_inputs/noisy_address_mass_lean/README.md)

## LD01/LD07-E130 · Compare address schedules under probability and log loss

In **96** fresh generated streams, train the same factored reader under both probability and per-answer log loss with 2% uniform smoothing. Cross the fixed narrow and broad-to-narrow schedules. The four matched arms share data and 1,024 updates, with final weights sealed before generating the independent test contexts.

Under log loss, the scheduled arm finds all eight held addresses in **95/96** and the fixed arm **0/96**. The paired effect is **+98.96 points [96.88, 100.00]** and all known addresses are exact. The matched conditional answer-token perplexity is **24.869 → 2.042**. The probability-loss replication gives **31/96** versus **0/96**. Direct completion still solves **96/96**. The log-loss effect concerns controlled answer selection with an explicit factored query, and full language-model perplexity is measured separately. [Sealed objective comparison and wider metrics](../../scripts/replay_inputs/factored_address_objective_cross/README.md)

## LD06/LD12-E131 · Qualify forecasts revised for the same valid time

Freeze the publisher's first six storm listings per selected basin–season across four blocks. Compare an older routine 24-hour forecast and a newer 12-hour forecast for exactly the same valid UTC instant, using issued times 12 hours apart. The original parser qualifies **2/4** blocks. Both independently updated parsers recognize a documented status token adjacent to UTC without changing the source boxes or chronology. On the same **46** downloaded bodies and **2,068,998** response bytes, the corrected qualification passes **3/4** blocks. All **21** typed storm pairs comprise **10** changed and **11** stable rows. Exact grouping and matching retain **five** independent changed–stable pairs.

The fixed number field is forecast maximum sustained wind, and the stable controls compare newer evidence even when the numeric value stays fixed. Duplicate or overlapping storm groups and date reuse are excluded. The published products supply a verified advisory issuer clock. Historical first web delivery is unobserved. The result qualifies source geometry only. [Issuer clocks, both parser receipts and replay](../../scripts/replay_inputs/nhc_issued_revision_source/README.md)

## LD04/LD05-E132 · Test terminal position and digit identity separately

Train **20** paired post-SiLU rotary fits across high-first or low-first order and either a terminal digit or a neutral terminal query. Keep the same three token identities, read position, requested event, held codes, and budgets. The known competence gate passes only for the high-then-low direct layout. The registered mechanism decision remains unresolved.

Descriptively, switching the final digit changes the familiar rival preference by **18.15 points [14.89, 21.37]** across direct layouts and **0.11 [−0.05, +0.37]** across neutral layouts. The alternative mean-rival readout retains the directions. Same-high rivals have displacement 1–7 and same-low rivals 8–31. Their distance support is disjoint, and the effect concerns layout changes over the same candidates. Low neutral competence limits mechanistic attribution. [Twenty fits, locked calibration and full gate](../../scripts/replay_inputs/contextual_copy_digit_factorial/README.md)

## LD00/LD13-E133 · Test a two-label projection at full decoder parity

On the same **36** FewRel quartets and full uncached BF16 Llama, reuse the exact prompt preparation and compare all-vocabulary projection against the two frozen A/B rows. All **589,824** checked warmup hidden values are bit equal. The restricted projection matches **783/864** timed A/B bits and every individual and pooled decision or tie. The paired elapsed ratio is **0.98211 [0.98057, 0.98275]** and peak is essentially unchanged. This misses the registered 2% speed target and raw-fidelity gate. Joel Harley job **53707804** completed in **1:09** on one RTX PRO 6000. [End-to-end timing, numerical fidelity and replay](../../scripts/replay_inputs/fewrel_llama_restricted_head_hpg/README.md)

## LD06/LD12/LD13-E134 · Switch a real record key with named teams held fixed

On the **12** held-out Retrosheet winner-changing doubleheaders, all eight frozen readers score **0/12** strict complete units. This includes untouched Llama, KAM and dot adapters at each of three matched seeds, and SmolLM3. In eight stable controls, untouched Llama gets **2/8** and SmolLM3 **1/8**. The exact displayed-record lookup and run-total comparison is complete on all **20** units. The matched KAM–dot reversal gate misses. Stable-control pooled NLL is **0.02678** nats lower for KAM [0.00852, 0.04385], a separate secondary metric.

For the independent guard, each of valid, absent date and ambiguous slot contributes **40** logical questions. The CUDA readers reject zero in either invalid cell. SmolLM3 rejects both invalid cells and all valid questions. No model meets the development threshold criterion. The GPU attempt restores the registered autocast and adapter Boolean mask contracts through two audited retries. Final Joel job **53707823** completes in **2:56** on one RTX. [Matched seeds, guard and retry provenance](../../scripts/replay_inputs/retrosheet_frozen_reader_comparison/README.md)

## LD06/LD12-E135 · Expand historical issuer-time forecast revisions

Use disjoint **2009–2020** basin-year blocks and freeze the storm roster before accessing the exact forecast lines. Both separate development blocks qualify. All **eight** held blocks pass and support **27** independent matched changed–stable comparisons, exceeding the floors of six blocks and 24 matches. The final parser retains **135** storm pairs from **276** pinned advisory bodies. The total acquisition is **11,750,244** bytes. Temporal component coalescing changes the held maximum from 28 to 27.

The reserved fit gate misses because Eastern North Pacific 2010 has seven changed and zero stable eligible rows. Frozen inference remains admitted as a separate comparative experiment. The source clocks are the stated issuer and valid times. [Independent expansion, capacity checks and exact replay](../../scripts/replay_inputs/nhc_issued_revision_expansion/README.md)

## LD01/LD07-E136 · Stress the address schedule with width and correlated distractors

Move to **64** candidate lags, **48** known digit combinations and **16** held combinations. Generate neighboring symbols from a repeat-or-redraw Markov process with repeat probability **0.60**, and keep 15% training answer corruption. Compare the fixed narrow and scaled broad-to-narrow schedules with identical 15-parameter models, 1,024 updates, and **48** paired streams.

The scheduled arm gets all held addresses in **13/48** versus **0/48**, **+27.08 points [14.58, 39.58]**. Conditional answer perplexity improves **24.334 → 1.972**. The schedule still misses complete accuracy, held macro and worst-code floors. Held address accuracy is **89.71%** and hard answer accuracy **92.01%**, with incorrect addresses sometimes carrying the right symbol. The weakest codes score **31.25%**. Direct completion solves **48/48**. Clipping rescues one edge address and changes no complete-stream results. [Fresh matched data, edge audit and scoring fidelity](../../scripts/replay_inputs/factored_address_markov_scale/README.md)

## LD04/LD05-E137 · Continue neutral-query fits without changing the operator

Continue eight fixed models for **1,024** original AdamW steps with both optimizer and model resume audited. On prospective known-only development, the two direct layouts reach **85.35%** and **96.15%** exact. The neutral layouts reach **23.93%** and **24.57%**, near the measured cue-blind modal reference of **23.76%**. Their target-versus-rival margins remain nonpositive. The continuation fails to qualify a neutral comparison. The separate held-code data and architecture mechanism decision stay unopened. [Matched continuation, registered stop and replay](../../scripts/replay_inputs/contextual_copy_neutral_competence/README.md)

## LD06/LD12-E138 · Separate exact record selection from score comparison

Re-run frozen SmolLM3 on the same **12** Retrosheet winner changes and **8** stable controls. A typed selector returns the exact original line for date, home, away and slot. Strict changed accuracy remains **0/12** and the stable count remains **1/8**. The simpler runs-only presentation reaches **6/12** changed and **2/8** stable. The simpler arm changes several presentation details together and reuses the original held cases. [Three matched presentations and original source credit](../../scripts/replay_inputs/retrosheet_selection_diagnostic/README.md)

## LD05/LD13-E139 · Qualify DROP literal yardage operands

Freeze a narrow rule that requires distinct role-anchored yardage clauses, two plausible shams and exactly one auditable subtraction target. Of **31** comparative matches on the labeled development source, **27** have ambiguous anchors and two lack the required one-quantity clauses. The remaining two fail gold or agreement checks. No case qualifies in **64** development or **192** confirmation components. The broader benchmark remains a distinct question. [Frozen source rule and independent replay](../../scripts/replay_inputs/drop_literal_operand_capacity/README.md)

## LD06/LD12-E140 · Check explicit numeric edits in GovInfo bill editions

An independent DOM and integer-cents audit verifies **96/96** texts against the official recorded digests and all **48** introduced–reported dates in order. The fixed identical-heading and one-dollar-literal rule supplies **seven stable** and **zero changed** pairs from four Congresses. The negative capacity result applies to this anchor and version rule, before any prompt or inference. [Scope, both extractors and qualification](../../scripts/replay_inputs/govinfo_bill_revision_source/README.md)

## LD01/LD07-E141 · Test a virtual boundary normalizer

Give missing positions a uniform emission under a virtual Gaussian lattice. Keep the same width, optimizer exposures and matched data for each of the IID and Markov regimes. All **64** population sign checks pass. Empirical unclipped edge recovery changes by **−1.04 points [−2.60, 0.00]** under IID and **+2.08 [−1.04, 5.73]** under Markov. Neither meets the rescue, interaction, or direction gates. Both trained normalizers put edge estimates toward the interior. A direct additive reference gives complete address recovery in **48/48** for each regime. Stop this normalization follow-up. [Controlled factorial and verification](../../scripts/replay_inputs/factored_address_boundary_factorial/README.md)

## LD06/LD12-E142 · Lock the wind and support reader panel

Hold the same four displayed documents, target valid time and storm identifiers fixed across the paired cutoff. Cross two document orders and mirrored options with questions for either the wind or its supporting advisory. Exact visible lookup and independently qualified sources agree on **928/928** inputs, including **864** for **27** held matched change–stable pairs in eight basin-years. [Panel integrity and clock definitions](../../scripts/replay_inputs/nhc_issued_cutoff_reader_panel/README.md)

## LD10-E033 · Verify support selection separately from stable payloads

Lean proves the ordered two-edition cutoff rule and eligibility, the support switch across the later issuance, and the separation between answering a stable value and citing the eligible version. The forecast's valid time may be later than the query cutoff while its already issued record is visible. [Eight declarations and compiler audit](../../scripts/replay_inputs/issued_support_lean/README.md)

## LD06/LD12/LD13-E143 · Compare frozen readers on NOAA evidence changes

All **seven** frozen Llama configurations and SmolLM3 get **0/27** strict joint changed, **0/27** strict changed support, and **0/27** strict stable support. Stable numerical response gets **27/27** for untouched Llama and each dot seed, **26–27/27** across KAM seeds, and **22/27** for SmolLM3. Exact typed lookup recovers **27/27** jointly in each cohort. Each of earliest, latest, first displayed, and last displayed reaches **27/27** stable values and **0/27** stable support. Both registered model gates miss. Never infer evidence recovery from wind correctness alone. Joel Harley job **53709625** completed in **3:29**. [Frozen outputs, reference and scheduler receipt](../../scripts/replay_inputs/nhc_frozen_reader_comparison/README.md)

## LD05/LD13-E144 · Score native scalar DROP reading without an answer marker

The same Llama backbone and three registered matched adapter seeds read **256** untouched passages on distinct official labeled-development components. No exact question or passage match occurs in the three checked adapter fit streams. The unmodified author scorer verifies all seven complete greedy-continuation score tables. Official EM / F1 is **0.00% / 7.34** untouched, **0.26% / 9.21** KAM, and **0.26% / 10.62** dot. The KAM-minus-dot EM difference is **0.00 [−1.04, +1.04]** points. The exact-match equivalence interval sits at a floor, and long or capped outputs are common. The result applies to this answer protocol and scalar subset. Joel Harley job **53711530** completes in **5:32**. [Matched scores and timing seal](../../scripts/replay_inputs/drop_scalar_benchmark/README.md)

## LD10-E034 · Find the minimum shared exact-support shortlist

Fix a finite panel of typed key/cutoff queries and a total record priority. With unchanged row identities and metadata, one subset of original rows preserves all exact as-of winners if and only if it contains the union of the distinct reference winners. That union is the unique minimum. Absence is preserved under any subset. For chronological priority, use recorded issuer time and a deterministic tie key. This cardinality bound concerns a shortlist shared before the query is known. A generated finite check covers **31,104** cases and exhibits a panel requiring **four** support rows and only **three** rows to preserve numeric values. [Twelve Lean declarations and finite check](../../scripts/replay_inputs/temporal_cutoff_shortlist_lean/README.md)

## LD13-E145 · Check article independence in TabFact Test-small

The fixed publisher Test-small panel contains **298** author-test tables with disjoint table IDs from their train and validation sets. Those other splits share **143** known article keys with the panel, representing **149** tables. Seventeen panel tables lack a mapped article. The page-disjoint full-panel gate fails before opening table text or labels. If standard accuracy is measured later, preserve the author roster, then report article-disjoint transfer as a separate comparison. [Publisher metadata and independent count](../../scripts/replay_inputs/tabfact_testsmall_article_audit/README.md)

## LD05/LD13-E146 · Verify source revision and page identity in VitaminC

Independent readback confirms **576** unchanged claims, **1,152** original evidence variants and the two-sided author revision witness in all **576** selected pairs. Exact formatting equivalence allows a larger source roster than strict rendered-string equality, which supplies only **83** independent test components. Public page metadata resolves **500/576** in the first pass and reveals at least **five** prior-reservation collisions missed by archived title matching. The source criterion fails before any model prompt. A separate prospective pass starts with current canonical page IDs and reservation resolution, then allocates splits. [Source, formatting amendment, privacy check and stop](../../scripts/replay_inputs/vitaminc_real_source_audit/README.md)

## LD06/LD12-E147 · Isolate clock representation and irrelevant storm records

Cross the full versus exact target-storm bank with raw versus redundant normalized issue and valid clocks. Verbatim source excerpts, real cutoffs, questions, mirror choices and the relative document order are verified across all **928** native views per arm. The generated target-only ISO fixture misses the required changed joint and stable support in untouched Llama. Batch-one and batch-four agree on all generated individual signs and ties, but the worst aligned margin difference is **0.375** versus **0.125** allowed. Stop before the natural development and held phases. Joel Harley job **53712953** completes in **1:04**. [Custody, renderings and generated stop](../../scripts/replay_inputs/nhc_clock_factorial/README.md)

## LD06/LD12/LD13-E148 · Measure how many archived rows a value actually needs

Two independent readers agree on **81,022** finite cells across six captured Philadelphia Fed series. A 64-record eligibility floor yields zero histories because each candidate has 47 records. Freeze a separate 40-record scope before any shortlist comparison. The fixed admitted dataset comprises **192** histories and **7,680** recorded cutoffs. An offline value-optimal selector with an eight-row cap recovers **100%** of numeric values in every series, using **598** original rows overall. Its exact support recovery is **7.79%**. The best possible exact support at this cap is **20%** on these equally weighted cutoffs.

The weighted interval optimizer matches exhaustive search on **14,214** generated sequence, weight and cap combinations. Its per-payload prefix-reward maximum tree and quadratic reference match all selected rows on timed inputs. The streaming solver takes **0.028–0.040×** reference time at width 2,048 under one local CPU worker. Both the capacity and performance comparisons apply to typed immutable original rows and the registered offline objective. [Source stops, archive counts and paired timing](../../scripts/replay_inputs/temporal_payload_capacity/README.md)

## LD05/LD13-E149 · Score native TabFact Test-small on the registered Llama readers

The official **298** tables yield **1,998** released statements after exact author filtering, with **1,997** under the historical evaluator's first-row handling. Untouched Llama, KAM and dot reach **58.54%, 62.63%, 63.29%** on the historical table denominator. KAM minus dot is **−0.67 [−1.94, +0.62]** points, with negative point effects in all three fits. Correctness in both individual answer orders is **11.82%, 1.30%, 0.98%**, respectively. The primary two-order pooled scores and strict both-order sensitivity describe different behavior. The official table-level split and the earlier failed article-level audit have distinct scopes.

The uniform worst-width GPU forecast stops before any scoring in **53722023**. The label-free padded-width profile halves the projected runtime and preserves the original batches and scoring. Joel Harley RTX job **53724679** completes in **15:23**. [Source, two denominators, option order and resource receipts](../../scripts/replay_inputs/tabfact_standard_benchmark/README.md)

## LD10-E035 · Verify exactly which original rows preserve all payloads

For one ordered typed key, query at every recorded cutoff and select the last eligible retained index. Lean verifies that the starts of equal-value runs are necessary and sufficient for exact payload answers, and form the unique minimum shared subset. A return to the first of two distinct values, as in $a,b,a$, requires all three rows. An independent exhaustive audit checks **335,923** subsets across **3,280** histories. A chronological check on the same Philadelphia Fed data reproduces the **598** required rows and finds at most **five** runs per history. [Seventeen Lean declarations](../../scripts/replay_inputs/temporal_payload_runs_lean/README.md) · [Native run count](../../scripts/replay_inputs/temporal_payload_capacity/receipts/run-starts.json)

## LD06/LD12/LD13-E150 · Replicate the typed retention comparison on Eurostat

The same cap and objective apply to **192** 40-record day-stamped Eurostat histories. Cap eight gives **99.26%** numeric exactness, **11.97%** original-edition recovery, and a separate **20%** maximum exact support under equal recorded-cutoff weighting. The numeric threshold clears in every country. All cutoffs remain exact on **157/192** histories, with a maximum of **14** run starts. Calendar-day weighting gives **99.31%** numeric and **12.22%** exact support for the numeric optimizer. Both source access and independently executed selections preserve the exact native fields. [Cross-source replication and readback](../../scripts/replay_inputs/eurostat_payload_capacity/README.md)

## LD05/LD13-E151 · Resolve official article identities before allocating VitaminC

All **790** official metadata requests succeed and resolve **7,703/7,708** candidate revisions and **2,326/2,681** candidate aliases. Only **6,388/28,977** previously reserved folded titles resolve. The gate stops on **22,589** unresolved prior aliases before a new prompt or score. An independent local audit reconstructs the original displayed spellings of all **28,977** reservation keys from the pinned source projections. The original projections contain titles. Start the next official mapping check with those recovered original title spellings. [Archived transport and semantic source stop](../../scripts/replay_inputs/vitaminc_canonical_source_audit/README.md)

## LD10-E036 · Check margin limits at an inclusive issue cutoff

A continuous score margin that has strict opposing signs on the open sides of the issue boundary must tie at the boundary. Its nonzero margins can be arbitrarily small on both sides. On a bounded discrete grid of step at least $\delta$, using $t-\lambda\max(0,t-q)$ with $\lambda\delta>T$ orders eligible records by their issue times and keeps future scores below zero. The pairwise error allowance follows from the positive gap $\min(\delta,\lambda\delta-T)$. These statements assume typed numeric clocks and a fixed finite range. [Nineteen Lean declarations and exact-rational fixture](../../scripts/replay_inputs/temporal_clock_rank_lean/README.md)

## LD05/LD13-E152 · Extract an unambiguous signed value from sealed DROP outputs

Keep the original DROP scores. A separate parser frozen before its individual response review credits one distinct signed value and abstains on ambiguous multiple values. It gets **26/256 (10.16%)** for untouched Llama, **87/768 (11.33%)** for KAM, and **119/768 (15.49%)** for dot. Of these correct responses, **24/26**, **87/87**, and **115/119** already ended at EOS. Hindsight credit for any matching number gives a different architecture order and serves only as an upper diagnostic. Recheck wording and token budget under a prospective paired protocol on fresh source components. [Frozen parser, output custody and full count table](../../scripts/replay_inputs/drop_format_diagnostic/README.md)

## LD05/LD13-E153 · Separate numeric answer wording from decode budget

On **128 fresh** scalar DROP components, cross the original short-answer wording and a number-only instruction. Use each greedy 96-token trace and its exact 32-token prefix. The short instruction gives **0.00%, 0.00%, 0.26%** official EM for untouched Llama, KAM and dot. The number-only instruction gives **49.22%, 48.70%, 47.92%** and passes the untouched competence floor. Untouched's wording effect is **+49.22 [40.63, 57.81]** points. No arm changes official EM when extending either wording from 32 to 96 tokens. The separate signed exact scores for number-only are **40.63%, 40.36%, 38.28%**.

The fixed KAM-minus-dot number-only difference is **+0.78 [−3.13, +4.95]** points in official EM and **+2.08 [−2.34, +6.77]** in strict signed exactness. The architecture decision remains inconclusive. The runner verifies effective end-of-text and end-of-turn IDs. HPG Joel Harley job **53725583** completes in **6:25**. [Paired prompt, trace and grade](../../scripts/replay_inputs/drop_format_prompt_budget/README.md)

## LD06/LD12/LD13-E156 · Test payload retention under paired arrival delays

Reuse **384** pinned archive histories and independently simulate late receipt by issue rank. At a maximum delay of eight slots, the Fed and Eurostat minimum exact subsets require **1.91** and **2.06** additional rows on average. One-clock compression loses **6.85** and **7.55** supported-accuracy points. Both added-row estimates miss the three-row floor. At the maximum delay of 32 the additional capacity rises to **3.77** and **3.71** rows. The exact two-clock selector preserves every tested output, including absence. The arrival lags are simulated, and the archived payloads are original.

The ordered-step implementation matches an independent grid oracle and exhaustive subset checks. On generated 4,096-row cells it matches every selected row and takes **0.017–0.021×** as long as the grid reference on one local CPU worker. [Full lag table, paired intervals and timing](../../scripts/replay_inputs/bitemporal_payload_replay/README.md)

## LD10-E037 · Verify minimal exact retention across issue and arrival clocks

A row is necessary when its addition changes the full previous issue prefix's payload at any knowledge cutoff after its arrival. Lean proves that the union of these changing rows is sufficient and uniquely minimal. Checking the distinct recorded arrival times captures every possible witness. With monotone arrivals the condition reduces to the one-clock run starts. With reversed arrivals two consecutive identical values may need both original records. The exhaustive fixture checks **271,453** subsets. [Twenty-one warnings-as-errors Lean statements](../../scripts/replay_inputs/bitemporal_payload_capacity_lean/README.md)

## LD00/LD13-E155 · Reuse one exact table prefix across batches

On 48 held TabFact tables, a prefix computed once per table reduces paired median prefill time by **42.30% [36.80%, 44.00%]** versus recomputing at the identical cut. The shared and recomputed paths match all **6,096** measured logit values bit for bit and use the same incremental peak allocation. Reusing the table cut reduces time by **65.80%** versus ordinary full prefill, with **53.17%** higher incremental peak and **92/1,524** paired pooled sign-or-tie changes. Against longest per-batch cache reuse, sharing per table reduces time by **42.29%** and differs on **16/1,524** pooled outcomes. Four observations per claim are repeated, with intervals resampling source tables.

The restarted HPG job **53727553** completes in **5:20** after a commissioning-key repair. Only the same-cut comparison passes the exact output gate. Measure the full-path numerical guard on a fresh held table panel before claiming parity with ordinary prefill. [Runtime, shape and independent fidelity audit](../../scripts/replay_inputs/tabfact_shared_table_prefix/README.md)

## LD05/LD13-E159 · Calibrate when one answer order can suffice

Fit a label-free slot offset and a grouped residual cutoff on separate sets of 64 table components each. On 1,167 claims from 164 untouched components, the selective single view saves **0.34%, 1.61%, 4.54%** of all views for untouched Llama, KAM and dot. Accuracy changes by **−0.09, −0.03, +0.03** points and disagreement is at most 0.09 points. Each checkpoint misses the preregistered 20% view-saving threshold. Keep two orders in the benchmark and pursue the exact shape-matched reuse path. [Sealed inputs, aggregate and recurrence](../../scripts/replay_inputs/tabfact_order_calibration/README.md)

## LD00/LD13-E161 · Count remaining exact prefix reuse work

With identical held inputs, an ideal table-prefix trie needs **43,689** logical token transitions and **17,000,342** logical causal pairs. Those are **17.97%** and **21.02%** below unpadded once-per-table reuse. The tested shape-preserving sibling schedule increases dispatches from **243 to 925**. A trie confined to each existing batch captures most of the available work savings, leaving only **2.46%** additional token transitions under the global ideal. The studied straightforward schedule misses the dispatch gate. [Pinned count profile and independent token replay](../../scripts/replay_inputs/tabfact_prefix_trie_profile/README.md)

## LD10-E038 · Verify the least exact deterministic prefix-state work

For a fixed causal transition, the union of nonempty requested prefixes is the unique least ancestor-closed evaluation plan. With positive work per state it uniquely minimizes work defined on evaluation sets. Increasing-depth execution realizes the ideal count, and a two-batch independent computation repeats exactly the shared prefix-state work. Split and unsplit evaluation agree for the same deterministic step. [Fourteen Lean statements and finite audit](../../scripts/replay_inputs/prefix_trie_work_lean/README.md)

## LD05/LD13-E154 · Score a standard synthetic UUID retrieval task

In the pinned NVIDIA RULER MultiKey-3 task, all seven checkpoints score **128/128** at 4K. On an independent 8K roster, untouched Llama scores **122/128**, KAM **364/384** and dot **361/384**. The paired architecture difference is **+0.78 [−0.78, +2.60]** points. Every response includes a single distinct UUID with surrounding characters. The parser reproduces every NVIDIA hit count and the separate whole-response exact-match score is zero. HPG job **53726163** completes in **23:37**. Shift follow-up to natural final-word context use rather than treating this single synthetic task as a long-context generalization result. [NVIDIA protocol, full metrics, and independent two-width grade](../../scripts/replay_inputs/ruler_multikey3/README.md)

## LD05/LD13-E158 · Resolve restored names and exact earlier source revisions

The authenticated follow-up resolves **28,473/28,977** exact prior titles and verifies **7,701/7,708** exact earlier same-article parent revisions. All **718** fresh requests complete. The remaining **504** prior aliases include 503 official missing-title responses and one outside the article namespace. They do not equal the known candidate titles under the earlier folded key. Historical redirect membership is unresolved. The registration stops before making prompts or scoring. Resume this design when authoritative historical identities cover the residual set. [Offline replay and stopping receipt](../../scripts/replay_inputs/vitaminc_historical_identity/README.md)

## LD00/LD13-E162 · Guard the pooled decision against ordinary full prefill

At a fixed pooled radius of **0.375**, the guard accepts a shared-prefix batch only if every claim clears the radius. It otherwise reruns the original full B4/B2 group. On **48 fresh** exact-grid-distinct tables it matches **1,185/1,185** repeated pooled signs and ties and skips **195/609** full replays. Plain reuse differs on **120/1,185**. Full replays match all independent full logit bits for their groups. The guard is **9.99%** slower in the paired median and its point speed and positive lower bound fail. Keep both measured results next to the same-cut exact speedup. HPG job **53730869** completes in **3:50**. [Registered rule and full result](../../scripts/replay_inputs/tabfact_guarded_full/README.md)

## LD09/LD12-E163 · Fit matched online readouts to frozen route and dense features

With shared K1 starting logits and 256 online weights, the learned route feature gives **2.24861** nats early after an unannounced switch. The dense feature from the same frozen decoder gives **2.20410**. The paired difference is **+0.04451 [0.00991, 0.07100]** nats, with the dense feature leading in all three seeds. The route improves late stable loss against its own frozen model by **0.14876** nats. The exact Bayesian permutation count gets **1.14933** early and **0.47023** late under the declared generated prior. Test information-equivalent support and value coordinates before attributing the gap to the loss of information in the routing features. [Protocol, eight-symbol oracle, and independent replay](../../scripts/replay_inputs/decoder_prequential_readout/README.md)

## LD10-E039 · Verify AdamW trajectory transport for equivalent parameter scales

For a coordinate scaled by a positive factor $a$, the gradient and first moment divide by $a$, and the second moment divides by $a^2$. Scaling the learning rate by $a$ and dividing both stabilizer and decay by $a$ preserves the corresponding update. Lean covers varying rates and bias corrections, and proves an update mismatch for native hyperparameters with a positive stabilizer, nonzero first moment and nonzero rate. The exact-real result informs the paired GPU training check, which measures the actual numerical kernel and learned transfer. [Fifteen verified statements and rational fixtures](../../scripts/replay_inputs/adamw_diagonal_gauge_lean/README.md)

## LD10-E040 · Verify the closest guarded displacement at equal norm

When a realized optimizer displacement increases the linearized retention loss, subtract its guard component and normalize the nonzero remainder to the original length. Lean proves this is the unique closest equal-length displacement with nonpositive linearized loss change. The cosine to the native update is the fraction of its norm left after subtracting the normal component. Matching that cosine and the norm matches the Euclidean edit size. Finite loss can still rise along a direction with zero linearized effect. [Thirteen Lean statements and 4,000 rational comparisons](../../scripts/replay_inputs/guarded_update_geometry_lean/README.md)

## LD09/LD12-E167 · Qualify equal-size edits to the realized AdamW step

Generated CPU trials across both residual adapters check **432** optimizer advances and **288** target or placebo edits. All edits preserve the original post-AdamW counters and moments bit for bit. The maximum relative norm error is about **2.02 × 10⁻⁸** across FP32 and FP64. A native continuation test would require verified new-domain acquisition, a separate old-domain interference pilot, fresh held source and matched wall constraints. Native outcome and restoration remain open. [Prospective protocol and replay](../../scripts/replay_inputs/realized_adamw_retention_design/README.md)

## LD06/LD12/LD13-E165 · Revisit exact retention at observed publication times

The UK Office for National Statistics calendar and dated file headers establish the release clock for **12** closed monthly GDP vintages. CSV and XLSX independently match every one of **16,200** parsed monthly cells. In two limited blocks across four series, one-clock compression retains **116/216** rows and matches **439/448** whole-month requests. The exact month-cutoff optimum retains **117** and matches all **448**. The all-original-row-prefix problem requires **119** rows and has 29 errors under one-clock compression. A 2026 subcohort has the same retained count in one-clock and exact month policies and different row identities. All counts describe this complete observed panel and share publisher release blocks. [Observed clock, exact capacity and independent solver](../../scripts/replay_inputs/ons_observed_vintages/REPLAY.md)

## LD04/LD05/LD13-E164 · Measure native final-word context use

Untouched Llama, fixed-memory KAM and dot score **71.86%, 71.93%, 71.94%** on all **5,153** LAMBADA OpenAI final words. Holding tokens and positions fixed while masking earlier keys reduces the three scores to **31.36%, 31.55%, 31.25%**. Full word perplexity is **3.105, 3.274, 3.302**. The KAM-minus-dot full accuracy difference is **−0.01 [−0.48, +0.45]** points, and the context-use difference is **−0.31 [−0.94, +0.31]** points. Both miss their registered gates.

All 5,153 source rows match the original OpenAI JSON in order. The adapter-fit scan detects no exact complete passages. Generated GPU interventions validate fixed positions and isolation from masked or future IDs. Job **53731697** completes in **8:16**. Follow up with a blinded earlier exact-word occurrence audit and a separately identified live-token top-four versus soft comparison. [Official full score, fixed-position ablation, and custody](../../scripts/replay_inputs/lambada_context/README.md)

## LD09/LD12-E166 · Change online coordinates with the feature information held fixed

An invertible 32-dimensional map connects the same route features in support and value coordinates. Tight covariant replay checks reproduce the original predictor before changing the optimizer metric. On the new held episodes, native route values again lose to within-K1 dense attention by **+0.05037 [0.01011, 0.08362]** nats early after a switch. An isotropic update in support coordinates adds **+0.02500 [0.00016, 0.07130]** nats to the native value update. All three matched coordinate maps have full rank. The result concerns the fixed generated task and its update rule. [Independent exact-information replay](../../scripts/replay_inputs/decoder_coordinate_readout/README.md)

## LD04/LD05-E168 · Separate distal lexical occurrence from other context

The blinded LAMBADA source classification gives **2,434** distal-only exact words, **1,042** with no occurrence, **1,187** local-only, **423** with both, and **67** crossing or unsupported. On distal-only passages, all three readers gain about **73** accuracy points from opening early context. Without an exact occurrence they gain approximately **19**. The registered distal-minus-none KAM-versus-dot change in context-related NLL reduction is **+0.05629 [0.02952, 0.08278]** nats per word. The corresponding exact accuracy difference is **+0.72 [−1.15, +2.71]** points. The labels describe observed word occurrence. A direct test must mask the occurrence separately from a matched sham. [Sealed stratified results and lexical audit](../../scripts/replay_inputs/lambada_lexical_occurrence/README.md)

## LD06/LD12-E172 · Replay irreversible retention at actual release times

Two ONS original rows first become necessary one and two releases after their own publication. On all **1,568** original-prefix queries, permanent discard at birth changes **3** outcomes even with complete visibility at that birth. Rechecking after one later publication leaves **2** errors. Rechecking after two leaves **0**, with **186** retained or still buffered at the end of both blocks versus **119** hot rows for the reference with complete cold storage. All observed differences are numeric. [Atomic release policies and exact replay](../../scripts/replay_inputs/ons_live_retention/README.md)

## LD10-E041 · Verify retrospective retention and a deletion counterexample

The unique minimum original-row subset through a fixed knowledge horizon is formed by all rows with a witness in any historic issue-prefix query. It can grow when the horizon advances. Two histories with equal past queries and equal retained subsets can differ after the same new predecessor release. If every source row in an issue prefix has arrived, Lean proves that its membership in the final exact subset is already settled. [Thirteen checked statements](../../scripts/replay_inputs/live_payload_retention_lean/README.md)

## LD02/LD09/LD12-E169 · Qualify one common whitening rule for routed and dense features

On unlabeled development inputs, routed raw sampled ranks are **11, 10, and 30** of 32, while all three dense ranks are 32. All six settings also exceed the frozen limit on directions at or below the tied ridge floor. The equal-treatment whitening protocol stops before generating held episodes. Independent SVD reproduces all counts. Use these development spectra to frame a separate, fixed-rank question. No whitening outcome is available. [Frozen gate and SVD readback](../../scripts/replay_inputs/decoder_whitening_gate/README.md)

## LD04/LD05/LD13-E170 · Compare trained live hard and soft token selection on native text

With the same original six continued checkpoints and **5,153** LAMBADA cases, exact word accuracy is **71.95%** for top-four linear and **71.83%** for soft linear. Their difference is **+0.12 [−0.17, +0.39]** points. Token perplexity increases by **0.068% [−0.238%, +0.521%]** under hard selection. Every checkpoint passes the actual last-32 isolation gates. The context-change interaction is **−0.05 [−0.39, +0.28]** points, and neither direction clears the registered primary or secondary cutoff. Use this as native quality evidence for the tested live-token implementations. Sparse serving latency requires another operator. HPG job **53734821** completes in **6:43**. [Exact checkpoint and paired benchmark results](../../scripts/replay_inputs/lambada_live_selector/README.md)

## LD02/LD09/LD12-E173 · Match eight-dimensional online features

With the same fixed K1 decoder per seed, dense has lower early expected loss in all three seeds at full rank and under both rank-eight projections. Route-minus-dense loss is **+0.04187 [0.03142, 0.05258]** nats at full 32D, **+0.04081 [0.03044, 0.05146]** under PCA8 and **+0.04209 [0.03047, 0.05388]** under fixed random8. The PCA result misses both the closure and absolute route improvement goals. The same tested rank leaves room for different information or concentration across the two feature taps. [Fixed seeds, fresh cohort and exact replay](../../scripts/replay_inputs/decoder_matched_rank/README.md)

## LD00/LD12-E174 · Index exact release-time witness updates

At **65,536** records, Fenwick indexing reduces exact processing time **93.3–98.0%** on ARM64 and **94.7–98.7%** on AMD EPYC at 1,024 and 4,096 releases. The scan wins at 4,096 records and 32 releases on both devices. The ordered tree and index agree with the full first-witness vector at all six shapes and repeats. Time includes allocations and processing from the same generated prebucketed records. HPG CPU job **53735976** uses one core and completes in **23 seconds**. [Independent CPU replication and route timings](../../scripts/replay_inputs/live_payload_index/README.md)

## LD10-E042 · Verify exact incremental historical membership

With immutable payloads and atomic additions, an existing row’s immediate predecessor can change only when its new predecessor arrives in the batch. Check new rows and their visible successors. The union with earlier witnesses reproduces the full scan at every release prefix. This also fixes the first witness time for each position, independent of the lookup data structure. [Twelve checked statements](../../scripts/replay_inputs/live_release_update_lean/README.md)

## LD04/LD05/LD13-E171 · Mask a distant exact word against a matched old span

On **384** independently reserved components in the original LAMBADA development release, hide the one- or two-key exact occurrence, or hide a same-distance same-width non-target span. All original tokens, positions and recent keys are unchanged. Target-versus-sham accuracy drops **63.28 / 61.11 / 60.07** points in untouched/KAM/dot. The KAM-minus-dot word-loss sensitivity is **+0.13223 [0.08572, 0.17727]** nats, positive in all three pairs. This passes the frozen interaction gate. The accuracy interaction is **−1.04 [−3.73, +1.65]** points. Conditioning on a distant exact mention and a geometrically matched sham defines this intervention. Test whether restoring only these keys can recover the broader-context gains on different components. Job **53736419** completes in **2:32**. [Blinded causal comparison](../../scripts/replay_inputs/lambada_distal_key_mask/README.md)

## LD09/LD10-E160 · Rescale equivalent fitted adapters before native continuation

After **64** matched AdamW updates on PG-19, reciprocal rescaling changes held loss by **−0.017397 [−0.018911, −0.015901]** nats per target for KAM and **−0.011009 [−0.012672, −0.009325]** for dot. The interaction is **−0.006388 [−0.008642, −0.003922]** and all three seed pairs favor the larger KAM response. The primary and secondary magnitude gates pass. Continued dot has lower absolute loss in every seed. KAM and dot both reproduce their own logits and routes under coordinate-corrected transport. The result applies to this finite-training trajectory, with a native first displacement that changes in norm and direction.

Old Wiki/code loss has different descriptive changes across architectures while dot acquires more new-domain skill. Match realized new-domain improvement before attributing a retention advantage. The original held receipt stopped at Boolean serialization after computing the scores. Repaired job **53735273** reproduces all **31** numeric summaries and complete paired contrasts in **2:18**, with no repeated fitting. [Registered gate, 96 held windows, recovery audit and absolute score table](../../scripts/replay_inputs/llama_adamw_gauge_continuation/README.md)

## LD06/LD12/LD13-E175 · Audit stable support in official retail-sales revisions

Two blocks of four closed ONS editions pass actual release-clock checks. CSV and XLSX agree on all **608** typed cells. After one role per distinct series/month and exclusion of stable occurrences for components revised elsewhere, development has **79 revised / 1 stable** and held has **78 / 2**. The required stable floors are **16** and **24**. The typed executor matches the finite set of listed requests. The source stops before generating model prompts or scores. A future matched-age design must establish enough stable controls without allowing a revised component to enter both labels. [Dated source, exact replay and frozen stop](../../scripts/replay_inputs/ons_rsi_revision_source/README.md)

## LD09/LD10-E043 · Verify retention adjustment at a common acquisition target

For affine retention curves, correcting each arm by its true slope times its deviation from the fixed new-domain gain gives exact target retention. With estimated slopes, the two contrast error budgets sum the per-arm slope miss times gain deviation and the supplied remainder. A true gap greater than that sum guarantees strict sign. Fixed-time ordering can reverse after matching gain even with strictly monotone curves, and equal gains can both miss the target. Ten checked statements and an independent rational fixture verify these claims. [Lean scopes and executable counterexamples](../../scripts/replay_inputs/matched_gain_retention_lean/README.md)

## LD04/LD05/LD13-E177 · Restore only the distant target keys in native passages

On **384** new reserved LAMBADA passage components, restoring the exact target word to the last 32 keys recovers **23.39% [19.60%, 27.26%]** of untouched Llama's full-context word-loss benefit. A same-count same-distance sham gives **0.18% [−0.61%, 0.97%]**. The target alone raises exact accuracy from **3.39% to 8.33%** while full context gives **73.96%**. All untouched-model gates pass. The descriptive KAM–dot additional NLL recovery is **+0.17226 [0.12080, 0.22789]** nats/word versus the matched sham, with all three seed directions agreeing. The accuracy interaction includes zero. After the exact cue is available, most of the full-context benefit remains. Test whether the cue’s nearby context supplies additional information with the same number of keys. HPG scoring **53738527** completes in **2:59** and sealed grading **53739390** in **0:06**. [Prespecified recovery, exact masks and scores](../../scripts/replay_inputs/lambada_distal_key_addback/README.md)

## LD06/LD12-E178 · Check industry earnings vintage capacity before downloading values

The official ONS metadata covers all **458** advertised series. Zero positively attest the registered total-pay definition. A broader including-arrears sensitivity gives at most **30** nonoverlapping candidates per phase across the three prespecified revision opportunities, below the **32** combined stable and revision floors. Some 2025 actual release-clock and reference-month metadata also remain unresolved under the locked parser. Keep the source gate and preserve custody. [Metadata qualification and independently sourced follow-up](../../scripts/replay_inputs/ons_awe_revision_source/README.md)

## LD02/LD09/LD12-E179 and E181 · Check conditioning at fixed numerical rank

The eight-dimensional conditioning trial stops when fresh native route features in one seed measure rank seven at the frozen `1e-8` cutoff. Its conditioned features measure rank eight. At four dimensions all 12 tested streams meet numerical rank four. One route stream misses the separate spectral-margin floor, and one already well-conditioned dense stream can improve its condition ratio only **2.75×** versus the registered **4×** floor. Independent direct SVD reproduces the stops. Held episodes stay sealed. A different test uses certified offline readout fitting to examine available predictive information without the episode-local update transient. [Eight-dimensional stop](../../scripts/replay_inputs/decoder_fixed_rank_conditioning/README.md) · [Four-dimensional stop](../../scripts/replay_inputs/decoder_rank_four_conditioning/README.md)

## LD00/LD10-E044 · Verify a position-preserving compact causal carrier

The exact ordered list of admissible predecessor states matches each full masked query after removing invisible rows. Keeping absolute position IDs and the same pointwise row kernel yields visible layer equality at every finite depth. An explicit example with a removed middle row changes the relative lag when the retained rows are renumbered. Ten Lean statements and **10,480** ordered generated predecessor checks verify the stated model. GPU accumulation and execution shape require measurements. [Fixed-mask compaction proof](../../scripts/replay_inputs/causal_visible_compaction_lean/README.md)

## LD00/LD10-E182 · Admit physical compaction on the actual BF16 model

A tiny Llama fixture with the KAM and dot operators passes the generated layout checks on CPU. On HPG, the first untouched Llama checkpoint stops on the compound fixed word-NLL and greedy admission check for physical compaction. Job **53740482** ends at **0:23** before native scoring. The receipt does not distinguish the two checks. Keep the exact Lean guarantee scoped to a shared layer function and trace actual GPU stages before evaluating end-to-end speed. [Locked layout, eligibility test and scheduler receipt](../../scripts/replay_inputs/lambada_compaction_admission/README.md)

## LD02/LD09/LD12-E183 · Solve the matched global readouts to certified precision

Each 32-weight readout keeps stock logits and learns a global correction from independent generated episodes on four-dimensional routed or dense features. All six fits reach a maximum gradient norm of **3.63 × 10⁻¹⁰** and an objective gap bound of **6.61 × 10⁻¹⁶** under the registered strong convexity. Over **128** fresh paired episodes, route minus dense expected NLL is **+0.00544 [−0.01788, +0.03273]** in the early window and **+0.01609 [−0.00246, +0.03415]** for retention. Both readouts improve on stock. The dense lead and two-window equivalence both miss their gates. These supervised global fits and earlier online estimates answer different optimization questions. Test whether a frozen learned initialization helps the same causal episode-local rule on fresh histories. [Independent certificates, uncertainty and exact-count reference](../../scripts/replay_inputs/decoder_global_readout/README.md)

## LD06/LD12-E184 · Check official BLS vintage metadata access

The publisher describes three-digit non-seasonally adjusted histories in one vintage archive. The locked access check returns HTTP 403 from all eight metadata routes, and previously available public material binds only part of the history. Source qualification stops before accessing native values. An independent Federal Reserve release archive supplies a candidate with separately attested calendars for all ten intended release dates. The detailed series and revision opportunity framework still require verification. [BLS source check and separate Federal Reserve proposal](../../scripts/replay_inputs/ces_bls_revision_source/README.md)

## LD04/LD05/LD13-E180 · Cross the distant word with six nearby keys

On **256** new LAMBADA passage components, keep the true earlier word and replace the six same-distance sham neighbors with its actual contextual neighbors. Untouched final-word accuracy rises **49.22 [42.97, 55.47]** points to **65.63%**, versus **75.39%** with the full passage. The registered word-NLL gain is **3.94969 [3.56346, 4.33836]** and the interaction with true versus sham center is **4.09151 [3.66996, 4.52353]**. The exact neighborhood plus last 32 recovers about **91.1%** of the full-context word-log-loss benefit in this cohort. Descriptively, the paired KAM–dot difference in the true-center neighborhood accuracy gain is **+4.43 [0.91, 8.07]** points. The same-count intervention jointly changes neighbor content and location. Separate them in a new crossover before generalizing the mechanism. HiPerGator jobs **53740992** and **53741646** complete in **3:03** and **0:05**. [Prespecified factorial, source audits and locked result](../../scripts/replay_inputs/lambada_neighborhood_factorial/README.md)

## LD02/LD09/LD12-E185 · Warm start the same strictly online readout

On **128** newly seeded episodes, initialize the same rank-four online correction with its globally fitted weights. The early change from zero start is **−0.00937 [−0.01369, −0.00548]** nats for route and **−0.00699 [−0.00991, −0.00430]** for dense. Both miss the registered **0.02** practical gain. The zero-start early route–dense gap is **+0.03273** nats and warm start reduces it by **0.00239 [−0.00060, +0.00541]**. A strong zero-start dense readout leads the warm routed readout by **0.02336 [0.01315, 0.03333]** early. Online update count and causal labels stay paired. The warm arm uses additional prior fit data. Independent exact replay verifies all **154** paired intervals. [Fit custody, initialization-only controls and held results](../../scripts/replay_inputs/decoder_warm_online/README.md)

## LD10-E045 · Verify the regularized readout optimization certificate

For a supported objective with curvature lower bound μ greater than zero, Lean checks the global gap bound **‖g‖²/(2μ)** and the distance bound **‖g‖/μ** to a stationary optimum. An L2 ridge supplies the strong support under the ordinary base-loss supporting gradient condition. The proof also checks a version with measured gradient error and the finite simplex variance needed for the log-sum-exp curvature calculation. Floating-point gradients, applied derivative formulas and their numerical error are separate assumptions. [Eleven checked statements and rational replay](../../scripts/replay_inputs/convex_readout_certificate_lean/README.md)

## LD00/LD10-E186 · Locate the first BF16 compaction divergence

All **18** fixed-mask generated comparisons give the same allowed source keys and position IDs and repeat their own outputs bitwise. The first observed numerical difference is **layer 0 K projection**, after matching embeddings, input norm and Q projection. About **25.1%** of compared K values change at that layer with maximum absolute difference **0.0625**. Default and forced Math SDPA differ in **8/90** and **9/90** target argmaxes across the two layouts. The first untouched default add-back misses because a target decision changes within its registered word-loss tolerance. The diagnostic scopes model evidence to generated input and identifies where to isolate the linear projection. GPU **53741650** completes in **0:55**. [Sealed trace, kernel conditions and repeated controls](../../scripts/replay_inputs/lambada_compaction_drift_trace/README.md)

## LD09/LD10/LD12-E176 · Compare retention across three adaptation clocks

At a shared **19.970-second** measured fit budget, dot improves held PG-19 loss by **0.06764** nats per token versus **0.02261** for KAM. Old-domain loss changes **+0.03368** for dot and **−0.00271** for KAM. Fixed 64 updates yield almost the same differences. Separate development acquisition matching chooses KAM ages **32/32/20** and dot ages **6/6/4**. The held gain difference is **+0.004997**, paired 90% interval **[0.003266, 0.006902]**, so the prespecified equivalence gate misses. The slope-adjusted held retention difference of **−0.00983 [−0.01289, −0.00712]** is descriptive. The source guard explicitly authenticates the eleven permitted old-development validation matches while preserving held separation. [Matched sources, checkpoint choices, benchmark scores and job receipts](../../scripts/replay_inputs/llama_matched_acquisition_retention/README.md)

## LD06/LD12-E187 · Qualify industrial-production vintages at the same revision age

Ten immutable Federal Reserve G.17 releases agree with the publisher calendar at **09:15 Eastern**. Two independent native readers recover every first, second and third issue quantity across **96** four-digit industry/month components, with disjoint industry parent families between blocks. The exact four-decimal classification finds **0 stable / 0 confirmed revised / 48 continuing changes** in development and **3 / 2 / 43** on held. The stable and confirmed-revision minimums of **16** per block both fail. A new source question can compare provisional changes with separately labeled mature controls at the same publication boundaries. [Native exact source and frozen label criteria](../../scripts/replay_inputs/fed_g17_revision_source/README.md)

## LD09/LD10-E046 · Verify expected acquisition of a two-checkpoint policy

For two frozen gains bracketing the target, Lean checks that a corresponding sampling probability hits the target in expectation and uses the same weights for old-domain loss. The weighted endpoint calibration errors bound held acquisition error. A separate example proves that probability pooling can have a different log loss from checkpoint sampling. Eleven audited statements and a rational fixture establish these identities. Fresh calibration and held panels are needed to evaluate transfer. [Exact proof and prospective acquisition matching](../../scripts/replay_inputs/expected_acquisition_mixture_lean/README.md)

## LD04/LD05/LD12-E188 · Qualify annotated candidate cues in native GAP

The author's validation and test files admit **96 development / 384 held** snippets with exact candidate and pronoun alignment and disjoint normalized Wikipedia titles. The independent audit reproduces the selected source bytes and the known historical title exclusions. Redirect identity and uncovered title catalogs remain open. The source labels annotate the referent among marked candidates. Independent model competence must precede analysis of the window controls. [Publisher source, exact counts and source lock](../../scripts/replay_inputs/gap_annotated_candidate_source/README.md)

## LD04/LD05/LD13-E190 · Cross the token payload with its original locations

On the reused **256** E180 passages with the true center, the same real neighbors score **23.05%** in sham slots and **65.63%** in native slots for untouched Llama. Sham neighbors score **16.41%** in sham slots and **38.67%** in native slots. Holding the other factor fixed, both interventions matter. Mean word-loss reductions across the other factor are **0.92795** nats for content and **3.02174** for slots. The content effect is stronger at the native slots by **1.39007 [1.09272, 1.69970]** nats. All **10,752** original full, local and diagonal scoring rows agree exactly before unblinding. Strict novel-source distance-bin capacity reaches **17**, and its wider sensitivity reaches **70** versus **192** required. Treat the observations as exploratory and allow for unnatural crossed sequences. [Sealed crossover and paired effects](../../scripts/replay_inputs/lambada_neighbor_crossover/README.md)

## LD00/LD10-E192 · Isolate physical width at the first key projection

On RTX PRO 6000, stock BF16 K changes **949,533 / 3,815,424** aligned coordinates under a width-only change with the same flattened row indices. The fixed-width controls are exact across all **27** pairs. V also changes, and Q stays exact. FP32 without TF32 agrees before and after explicit BF16 rounding, and the isolated operators reproduce all **18** original forward-hook pairs. The measured isolated compact K projection rises from about **11.6 µs** on stock BF16 to **68.6–69.5 µs** with precast FP32 before rounding. Retain the full-model quality stop and evaluate the reduction policy separately on generated inputs. [HPG receipts, timing scope and replay](../../scripts/replay_inputs/lambada_projection_shape_audit/README.md)

## LD09/LD12-E193 · Enforce fresh old-domain retention calibration

The locked publisher WikiText test object is byte-identical to the earlier complete test. The independent article check reproduces **62** groups and **289,075** target positions, with zero independent article groups available against the floor of **24**. The cached Python pool has at most **228** prospective repository groups after known exclusions. Both domains are required, so the join stops before new training or held scoring. Qualify a fresh Wikipedia source as a separate transfer domain. [Publisher identity, replay and fixed stop](../../scripts/replay_inputs/wiki_retention_source_stop/SOURCE_STOP_REPLAY.md)

## LD06/LD12-E194 · Verify as-of values and exact editions at a publication boundary

Each phase supplies **48** changing provisional and **48** unchanged mature histories, with disjoint industry families across phases. All **576** exact typed cutoff probes return the correct four-decimal value and the latest available edition. For all **96** mature controls, the support edition advances even when the number stays the same. Reference age determines the class in this roster. A separate reader experiment can test exact value and edition recovery from the released records. The earlier same-age class gate stays closed. [Federal Reserve archive qualification and independent typed replay](../../scripts/replay_inputs/fed_g17_edition_lookup/README.md)

## LD09/LD12-E195 · Check capacity in a fixed English Wikipedia revision frame

Within a frozen shortlist of **64** English Wikipedia creation events across four dates, only **10** cutoff revisions have the required size. The four date counts are **3, 3, 1, 3**, each below its floor of **8**. All cutoff sizes resolve without acquiring prose. Even the combined pool falls below the later **24**-article independence floor. A separately chosen mature frame can test transfer with established article-length support. [Metadata-only replay and source limits](../../scripts/replay_inputs/wiki_creation_frame_source_stop/README.md)

## LD05/LD10-E047 · Verify how outcome interactions arise with additive logits

For fixed finite logits and two additive cue increments, the gold logit cancels from the factorial NLL contrast. The contrast is the log of the product of two baseline-softmax expectations divided by the expectation of their product. Its sign reverses that covariance's sign. Lean checks two explicit three-class additive constructions. When the base exp-weights are **2, 3, 3**, each cue alone leaves a losing distractor and both suppress different distractors, making the gold class the strict winner. The NLL interaction is **log(9/8)** and the hard-accuracy interaction is **+1**. This identifies a mathematical explanation compatible with an observed outcome interaction. A direct logit analysis is needed to measure contributions on the actual cohort. [Twelve checked statements and independent exact witnesses](../../scripts/replay_inputs/additive_logit_interaction_lean/README.md)

## LD00/LD10-E196 · Replicate projection arithmetic on an independent GPU family

On L4, the same width-only change alters **1,116,567 / 3,815,424** stock BF16 K coordinates. All fixed-width controls and both FP32 lanes remain exact. Stock Q also changes on L4, whereas it was exact on RTX PRO 6000. The fixed generated cases, model, operators and software versions are shared. Median isolated compact K time on L4 is **27.39–29.82 µs** for stock BF16 and **138.94–150.66 µs** for precast FP32 before rounding. The first submission stops at the inherited RTX-only device check. The second accepts the exact L4 name and preserves model and software identity checks. It completes in **0:56** within the L4-specific envelope. [Cross-device counts, timing, runtime amendment and replay](../../scripts/replay_inputs/lambada_projection_cross_device/README.md)

## LD04/LD05/LD13-E191 · Test the annotated referent across both choice orders

The untouched development reader scores **85.42%** pooled versus nearest-mention **57.29%**, opening the separate held role. On **384** held GAP cases, full pooled exact is **80.47 / 78.82 / 78.30%** for untouched, KAM and dot. Both-order exact is **54.43 / 48.18 / 29.34%**. Full versus the fixed anchor window improves untouched pooled accuracy by **8.59 [4.17, 13.28]** points. KAM pools only **+0.52 [−1.30, +2.52]** points above dot, yet lowers binary NLL by **0.03058** with a paired interval excluding zero. Diagnose margin and answer-slot effects before interpreting the strict-order difference. The candidate mentions and pronoun are supplied. [Protocol, scorecard and independently sealed readout](../../scripts/replay_inputs/gap_matched_annotated_reader/README.md)

## LD06/LD12-E197 · Test chronological reading before releasing held data

On **96** development components with two mirrored orders at each cutoff, untouched Llama recovers **0/96** complete value-and-edition histories and **88/192** pooled joint decisions. All three cutoff-blind controls achieve **96/192** pooled joint. Marginal edition and value accuracy reach **49.48%** and **69.27%**. The typed source succeeds on **192/192** joint decisions. The GPU score seal completes, and separate CPU grading exits with the predetermined competence stop. No held input is rendered. [Archived source, score and fail-closed gate](../../scripts/replay_inputs/fed_g17_reader_development/README.md)

## LD00/LD10-E198 · Restrict BF16 reductions at fixed software and hardware

The default RTX run reproduces the earlier isolated projection counts exactly. Disabling reduced-precision reductions cuts width-only K mismatches **949,533 → 1,419** and V mismatches **2,022,618 → 6,912**. Both still differ in every pair and miss the raw parity gate. Median isolated compact K timing changes by **−0.05% to +0.27%** across the three generated views. The precision flag also changes same-width Q results. An independent whole-model control must compare output fidelity with the stock reader before any serving claim. [Generated comparison, two separate gates and paired timings](../../scripts/replay_inputs/lambada_bf16_reduction_policy/README.md)

## LD09/LD12-E199 · Verify the documented origin of mature Wikipedia articles

The independently pinned editorial index supplies **266** potential title records. All four quarters offer verified age-and-size candidates. The second quarter exhausts all **54** post-prefilter titles and only **5** satisfy the locked corroborated creation rule, below the eventual floor of **6**. Nine other age-and-size candidates have no returned creation event under the registered traversal. The review stops without article bodies or PG-19 access. An alternative must establish its own public-time proxy and identity scope before inspecting content. [Mature frame, binding upper bound and exact replay](../../scripts/replay_inputs/wiki_mature_provenance_stop/README.md)

## LD05/LD10-E048 · Bound nonadditive loss changes and strict choice stability

The change in NLL from a logit residual is the log of the original softmax-weighted mean of the exponentiated gold-centered residual. Lean verifies the minimum and maximum residual envelope, every strict interior value of one two-class bound, the exact strict winner criterion and the factorial decomposition with independent per-view common shifts. The identity permits measuring the normalization contribution using additive counterfactual logits and bounding the remaining contribution. [Thirteen checked statements and exact rational checks](../../scripts/replay_inputs/logit_residual_bounds_lean/README.md)

## LD05/LD10-E200 · Separate softmax normalization from the measured logit contribution

On the reused **256** LAMBADA passages with the true earlier word, form additive counterfactual logits from the three baseline and one-factor cells. The observed interaction of **1.39007** nats per word decomposes into **−0.12754 [−0.17989, −0.08227]** from normalization with additive logits and **+1.51761 [1.23515, 1.80616]** from the actual-logit residual. Joint greedy accuracy is **40.23%** with the counterfactual and **65.63%** with the actual joint logits. Both earlier-word conditions fail the practical residual sufficiency check. All **17,920** original scalar rows match before source roles are released. This measures whole-model response and includes the changed causal geometry. It supplies no layer-level localization or independent confirmation. [Sealed logit decomposition and practical checks](../../scripts/replay_inputs/lambada_interaction_decomposition/README.md)

## LD00/LD10-E202 · Test whole-reader fidelity under the BF16 reduction policy

All **3,564** geometry checks pass. Across **27** generated cases, the stock, matched reduced-precision-disabled and stock-reference deployment contrasts pass the combined practical gate in **10, 11 and 12** cases respectively. Comparing the modified compact reader against the original physical reader changes **9/270** greedy token choices. Maximum absolute word NLL change is **0.27442** against a ceiling of **0.125**. The separate raw parity gate fails for every case. This withholds timing for the full reader and leaves the native evaluation closed. [Exact generated fidelity audit](../../scripts/replay_inputs/lambada_compaction_reduction_gate/README.md)

## LD06/LD12-E203 · Apply deterministic release eligibility to the frozen predictions

On the original **96** development histories, a mask keeping only the eligible edition improves pooled joint exact from **88/192 to 182/192**. A mask keeping only the target row improves it to **91/192**, and the fully typed choice gives **192/192**. Choosing from the wrong edition still recovers **87/96** unchanged mature values and zero exact editions. The diagnostic uses a supplied typed cutoff and the same frozen logits, with no new model or held role. This isolates edition ambiguity on the tested prompts. [Fixed predictions and control masks](../../scripts/replay_inputs/fed_g17_typed_output_mask/README.md)

## LD04/LD05/LD13-E204 · Attribute the strict GAP difference to answer-order loss

With full context, KAM gives **+18.84 [15.45, 22.40]** points in strict both-order correctness over dot. Mean pooled gain is **+0.52** points, and a reduction of **18.32 [14.50, 22.22]** points in order failures accounts for the rest by exact addition. Smaller absolute slot centers and larger gold-aligned margins both appear in all three fixed seed pairs. The anchor-window strict difference is **+21.18** points. Untouched Llama retains the highest absolute strict accuracy. The analysis reconstructs all **224** original aggregate cells exactly on the same 384 titles. A fresh title cohort is needed to evaluate one-pass correction. [Mirrored margin identities and matched effects](../../scripts/replay_inputs/gap_mirror_order_audit/README.md)

## LD06/LD12-E206 · Check independent six-digit industry alias capacity

Ten locked Federal Reserve G.17 catalogs share only **23** exact six-digit headings across **11** three-digit parent families before reservations and alias checks. The independent-phase design requires at least **32** headings and **12** families. The exact role-constrained count is **8 / 15** headings in development and held. Stop before acquiring Census metadata. Use a separate five-digit design if it can verify complete descendant membership. [Metadata constraint and independent upper-bound replay](../../scripts/replay_inputs/fed_g17_six_digit_alias_stop/README.md)

## LD00/LD10-E207 · Hold the CUDA projection arithmetic fixed across widths

Both the separate and fused fixed-order BF16 projections are exact across layouts in all **27** generated comparisons, with one compiled program per feature shape. The fused compact projection takes **90.30–90.45 µs** versus **65.92–65.99 µs** for the original-width stock Q/K/V calls. It takes about **1.48×** as long as compact stock Q/K/V. The hardware opportunity gate misses. Compiled numerical stability within an operator cannot replace agreement with the stock reader. [Fused implementation, fixed-input checks and timings](../../scripts/replay_inputs/lambada_fixed_order_projection/README.md)

## LD04/LD12/LD13-E205 · Check independent narrative book capacity

The publisher Children's Book Test has **five** official test books. The independent IBM BookTest roster remains unauthenticated. Existing title and identifier reservations cover all **100** official PG-19 test books. A separate constructed cloze design on previously unused publisher-train books has an upper bound of **5,816** distinct normalized title values after known exclusions. Its author, narrative genre and edition-family checks still require authenticated publisher metadata. The official catalog transport returned HTTP 503. No book prose was acquired. [Publisher pins, source ceiling and sample-size design](../../scripts/replay_inputs/pg19_native_cloze_source_preflight/README.md)

## LD06/LD12-E208 and E213 · Verify five-digit hierarchy capacity and source identity

The separate five-digit G.17 design gives **26** development rows across **10** parent families and **16** held across **7** after reservations. The official Census workbook route stops on metadata binding before any taxonomy bytes. The separately registered official manual PDF admits its announced **7.69 MB** size, then returns a different Last-Modified validator on GET. The verifier reads zero bytes. Transport evidence leaves the actual content identity and native alias qualification open. [Five-digit capacity and workbook stops](../../scripts/replay_inputs/fed_g17_hierarchy_e208/README.md) · [Separate official manual decision](../../scripts/replay_inputs/fed_g17_manual_transport_stop/README.md)

## LD00/LD10-E211 · Replicate fixed-order projection on L4

The independent L4 replay verifies both fixed-order implementations in all **27** layout comparisons. Compact fused Q/K/V takes **480.77–493.76 µs** versus **315.14–323.14 µs** for original-width stock. The isolated speed opportunity remains closed on both devices. The L4-specific guard passes at **15.28 GiB**. This tests generated layer-0 projection and holds software versions fixed across the two devices. [L4 replay, timing and exact output controls](../../scripts/replay_inputs/lambada_fixed_order_projection_l4/README.md)

## LD00/LD10-E049 · Verify arithmetic order as a separate premise

A fixed reduction tree gives equal outputs for two placements when the leaf inputs match, even with nonassociative arithmetic. A second theorem gives the same condition through a fixed list of partitions and a deterministic final reduction. Exact additive arithmetic gives the familiar flattened sum. An independent nearest-even rounding witness returns **0** or **1** for two parenthesizations of **256, 1, −256**. CUDA evidence still needs to verify the observed operator, layout and timing. [Nine checked statements and 7,203 integer controls](../../scripts/replay_inputs/fixed_reduction_schedule_lean/README.md)

## LD00/LD10-E210 · Compare fixed partitions with an ordered epilogue

On RTX PRO 6000 the four-part projection preserves cross-width bits in all **27** generated cases and keeps the predeclared FP32-reference guard. Compact Q/K/V takes **101.48–101.65 µs** compared with **65.47–65.67 µs** for original-width stock. The native-width variant is faster than the previous single fixed reduction and uses **24 MiB** of FP32 partials. Compact uses **15 MiB**, costs more than its single-reduction reference and misses the timing admission gate. An independent diagnostic localized the first smoke stop to a sign bit on an exact zero. Only that one comparison was repaired. [CUDA fixture, timings and scheduler receipts](../../scripts/replay_inputs/lambada_fixed_partition_projection/README.md)

## LD00/LD10-E212 · Identify the observed stock projection kernel changes

With the same visible coordinates, the compact and original stock BF16 K/V projections use different GEMM tiles and different split-K reduction inputs. Disabling reduced-precision reductions changes both reductions to FP32 input and leaves the **64×64 versus 128×64** tile difference in place. The three untouched fixture views still differ in **136 K** and **727 V** coordinates. Both policy settings preserve the Q comparison. The trace identifies launched symbols, leaving exact vendor algorithm matching as a separate generated test. [CUDA profile replay and independent verifier](../../scripts/replay_inputs/lambada_vendor_projection_dispatch/README.md)

## LD06/LD12-E217 · Check exact occupational title overlaps and owner components

Two independent ordinary transfers authenticate the same O*NET 30.3 tables after a distinct conditional request stopped before reading a body. Exact publisher titles supply **131/117** role-separated known/absent lexical controls. Ambiguous aliases supply **11/4** owner components against **8/8** required, with more than **98%** of eligible ambiguous cues in one component in each role. Preserve the ambiguity stop and qualify a separate exact-singleton task. [Original metadata and transport stop](../../scripts/replay_inputs/onet_alternate_title_identity_stop/README.md) · [Complete source and independent graph replay](../../scripts/replay_inputs/onet_complete_alias_owner_graph/README.md)

## LD06/LD12-E050 · Verify the whole-owner split condition

A split keeps every recorded alias whole exactly when the split is constant on each shared-owner component. Distinct-component evaluation cannot have more independent cases than the number of eligible components. Restricting the bank can turn a globally ambiguous title into a unique visible match or move a genuine owner's title outside the bank. The exact interpretation depends on the archive and visible scope. [Eight checked statements and enumeration](../../scripts/replay_inputs/alias_whole_owner_split_lean/README.md)

## LD06/LD12-E219 · Qualify a separate exact knownness comparison

Calibration and held each supply **96** matched pairs of exact unique publisher titles across **11** disjoint major occupation families per role. Every pair keeps the same eight bank rows across five repeated and controlled views. The typed lookup recovers all **960** decisions. The lexical abstention baseline selects its most conservative fixed threshold on calibration and gives **0/96** known, **96/96** absent and **0/96** strict paired on held. Absence is scoped to the eight visible rows. A frozen reader can now test exact bank interpretation independently of the failed ambiguity transfer. [Roster gate and separated replay](../../scripts/replay_inputs/onet_singleton_known_absence/README.md)

## LD05/LD10-E214 · Trace the LAMBADA interaction through observed residual boundaries

All **7,680** frozen historical likelihood and greedy rows agree exactly across ten views and three checkpoints. All six checkpoint-by-center combinations first exceed the registered practical threshold at the observed input to **layer 7**. **134/256** words with the true earlier word and **105/256** with the sham word clear the threshold there, before the first adapter attachment. A smaller nonzero contrast is already visible after layer-0 attention. The preceding sampled layer-3 exit remains below the prevalence threshold. Layers 4 through 6 remain unobserved in this trace. Absolute RMS increases at final normalization across the six comparisons. Relative to the sham-neighbor anchor, untouched true-center RMS decreases from **0.34293 to 0.32966**. This verifies descriptive depth on one fixed matched seed pair and a reused cohort. [Layer aggregates and exact custody check](../../scripts/replay_inputs/lambada_layerwise_interaction/README.md)

## LD05/LD10-E051 and E052 · Derive the signed telescope and the closest causal edit

With a fixed readout coordinate, the signed four-view interaction at the final stage equals the initial interaction plus the sum of signed increments. A common logit gauge may vary freely by stage and view without affecting any fixed pair-margin increment. A fixed nonlinear readout can produce opposite gains from two states with identical interaction. To set the interaction to zero at one layer, the unique minimum squared edit changes each of the four cells by one quarter of the contrast, with signs that leave the mean and both main effects intact. A 90-degree rotation within each hidden-coordinate pair gives an equal-cost orthogonal edit. The absolute interaction coefficient error from casting is bounded by the mean of the four absolute errors. Verify realized displacement and suppression before testing downstream causality. [Eleven checked results on signed trajectories](../../scripts/replay_inputs/layerwise_interaction_lean/README.md) · [Fifteen checked results on intervention and rounding geometry](../../scripts/replay_inputs/factorial_state_projection_lean/README.md)

## LD04/LD05/LD13-E209 · Replicate GAP order sensitivity and calibrate one presentation

The exact source excludes all 480 prior GAP title groups and 45,079 historical normalized keys. Untouched mirrored calibration reaches **78.13%** versus nearest mention **55.21%** on **96** separate source titles. Each checkpoint's positional offset is its mean signed center fitted without labels. On **384** fresh held titles, KAM gains **20.92 [17.19, 24.74]** points over dot on raw both-order accuracy, with positive effects in all three fixed seeds. Only **0.09** points come from pooled correctness. The reduction in order errors contributes **20.83** points. Corrected single-pass accuracy equals **81.25%, 79.95%, 80.12%** for untouched, KAM and dot, compared with pooled **81.77%, 81.68%, 81.60%**. All three pass the registered paired **±5-point** margin. The paired decisions differ for some questions. Time serving directly and measure transport to a different task before making a latency or wider reader claim. [Frozen holds and exact order arithmetic](../../scripts/replay_inputs/gap_fresh_order_calibration/README.md)

## LD00/LD10-E218 · Search a shared cuBLASLt descriptor across physical row counts

The generated K4096 by N1024 run finds **three of six** queried descriptors with strict bit agreement at M160 and two M256 placements. Separate vendor defaults fail exactness. The first exact descriptor takes **11.67 µs** compact versus **16.35 µs** original prefix, a paired **1.40×** ratio in favor of the compact projection. This result compares one configured vendor descriptor on both routes with synthetic inputs and exact sentinel checks. Wider output and full-reader deployment remain separate. [Generated matched throughput, errors and scheduler history](../../scripts/replay_inputs/lambada_vendor_shared_projection/README.md)

## LD04/LD12-E221 · Qualify metadata for a separate literary evidence task

The official LitBank catalog yields **49** distinct author components after a conservative name sensitivity and known reservations. PDNC yields **15** eligible components, below the held floor of 24. The combined frame includes 13 exact Gutenberg identifier overlaps. Some historical source metadata still lack author credits, and historical LAMBADA work IDs remain unresolved. These are conditional capacity results. Use the fixed LitBank roster to check exact quote-to-speaker support and same-shape sham geometry inside the new study. [Official bounded capture and independent component counts](../../scripts/replay_inputs/literary_native_evidence_source_preflight/README.md)

## LD04/LD12-E223 · Require matched evidence geometry in the literary speaker task

Official LitBank annotation coordinates match the shared token stream for **197/197** development quotations and **3,023/3,023** coreference mentions. All 197 marked speaker IDs resolve to the recorded cluster namespace. Only **2/12** reserved development author families, covering **3/197** quotations, admit a fixed local named witness, a distinct candidate foil and an equal-width same-distance nonoverlapping sham. The **8-family** gate stops this design before held source access or model use. A distal pronoun-stratum census lists 36 candidates before exact sham checks. A different native source or a separately registered distal design must establish its own controls. [Frozen source, span checks and generated geometry](../../scripts/replay_inputs/litbank_speaker_evidence_geometry/README.md)

## LD00/LD10-E218 wide · Separate physical row reduction from algorithm selection

At the prespecified fused output width N6144, all **three** queried configurations preserve every active BF16 bit across placements. Both independent defaults are also exact. The selected shared descriptor takes **61.20 / 61.21 µs** compact / wider prefix. The wider independent default takes approximately **145 µs**, versus **61.21 µs** compact. The first matched comparison isolates row count and is effectively equal. The second includes descriptor choice. Qualify the layer-zero checkpoint calculation before applying the generated result to a reader. [Wider GPU evidence](../../scripts/replay_inputs/lambada_vendor_shared_projection/README.md#fused-output-width-n6144)

## LD04/LD05/LD13-E224 · Freeze the complete labeled WinoGrande source

The official version 1.1 archive matches its prior size and checksum. The full **1,267-row validation** group qualifies across **821** registered components, with **192** separate training components for neutral calibration. The matched overlap and near-pair audit finds zero selected cross-role links. The A/B assignment uses visible length groups and remains balanced to within one per group. Untouched Llama reaches **112/192 (58.33%)** with the letter-choice prompt and exact two-order pooling, above the invariant lexical **99/192 (51.56%)** and below the registered **60%** minimum. The letter protocol stops before full validation scoring. Requalify a separate protocol using publisher-style candidate prefixes and suffix likelihood. [Source-side verification](../../scripts/replay_inputs/winogrande_order_source_preflight/README.md) · [Sealed calibration stop and exact replay](../../scripts/replay_inputs/winogrande_letter_calibration_stop/README.md)

## LD05/LD10-E222 · Check symmetric contrast removal on the registered GPU runtime

Across three pinned checkpoint assignments and four B8 widths, the no-op matches raw logits and the future-token controls pass. The projection retains at most **8.50%** of the generated interaction at final RMSNorm input and **4.29%** at layer 7 ingress. The largest realized movement difference versus the rotated control is **0.405% / 0.0481%** respectively. This verifies the generated implementation and leaves the fixed-cohort loss comparison to its separate causal run. [CPU and HiPerGator numerical checks](../../scripts/replay_inputs/lambada_symmetric_edit_admission/README.md)

## LD05/LD10-E053 · Separate head norm from basis dependence

Matching the original query and key norms after coordinatewise SiLU leaves the possibility of a ranking reversal. In an exact two-key fixture, a common reflection preserves the raw dot score. Interpolation from identity to SiLU reverses the ranking in the reflected basis just above **15/19** while it keeps the original-basis ranking. Channel permutation remains equivariant. This supplies a controlled transfer diagnostic when comparing matched nonlinear and affine variants. [Exact Lean statements and rational fixture](../../scripts/replay_inputs/norm_matched_silu_basis_lean/README.md)

## LD00/LD10-E228 · Replicate the shared exact narrow projection on L4

The independent within-L4 descriptor search returns **6/14** configurations that pass all three layout comparisons exactly. The first exact shared descriptor takes **27.75 µs** compact and **52.02 µs** at the wider prefix, with paired ratio **1.876×** and all **12** blocks favoring compact. Independent shape defaults fail their paired exactness gate. The original GPU measurement and inherited verifier finished. A supplemental report used the wrong lock filename and was recreated against the same frozen lock and sealed measurements, with no GPU rerun. [Device, source, result and report correction](../../scripts/replay_inputs/lambada_vendor_shared_projection_l4/README.md)

## LD05/LD10-E225 · Test the late interaction with a matched state edit

All **2,560** older untouched-model scores match before source orientation. At final RMSNorm ingress, symmetric removal adds **0.21077 [0.14765, 0.27455]** nats to joint-view word loss versus the rotated edit, and reduces factorial loss interaction by **1.83259 [1.49752, 2.16546]**. Exact word accuracy falls from **65.63% to 61.72%**. Both registered primary thresholds pass. The sham-center joint effect and the fixed layer-7 joint effect are each near zero with intervals spanning zero. The layer-7 edit is smaller and continues through more layers. The causal comparison applies to the untouched checkpoint and registered target coordinates on 256 reused passages. Test the normalization contribution and independent data separately. [Exact causal arithmetic, all outcomes and receipts](../../scripts/replay_inputs/lambada_symmetric_edit_causal/README.md)

## LD00/LD10-E230 · Test the shared fused descriptor with real layer-zero weights

The selected N6144 descriptor recovers exact cross-width projections on the generated Llama carriers and exact repeated raw outputs. The separate stock fidelity gate fails. Across the three compact carriers, differences cover **462,290 / 1,695,744 Q** coordinates, **470 / 423,936 K** and **1,991 / 423,936 V**. The compact fused path takes **61.80–61.86 µs** versus **59.72–59.79 µs** stock. It takes approximately 4.4% less time on the original width through its different numerical path. Close this candidate as an exact compact stock replacement under the registered gate. [Actual weights, isolated timing and exact checked receipts](../../scripts/replay_inputs/lambada_vendor_llama_qkv/README.md)

## LD05/LD10-E054 · Decompose the interaction around output normalization

The signed interaction after removing the pre-normalization contrast with frozen per-view gains equals the original normalized contrast minus the mean gain times the raw contrast. Gain recomputation adds the contrast of the edited state multiplied by the gain change. A shared gain commutes with the edit. Three additive test inputs characterize equality of all four gains when the scaling preserves additivity for every projected input. This separates the next frozen-gain and post-normalization comparisons at a fixed late site. [Seven Lean statements and 10,625 exact checks](../../scripts/replay_inputs/rms_gain_factorial_lean/README.md)

## LD06/LD12-E231 and E234 · Separate package archive transport from temporal capacity

Two PyPI metadata passes match across all **16** project groups, using **32** requests and **2.63 MB** of metadata. Three older source distributions have versions missing from their project version list, so the original source type gate stops. A separately registered scope beginning in 2018 removes those old artifacts under its date condition and reuses the prior transport. All **64** typed queries are known and both stable controls pass. The matched change count is only **2 development / 4 held** against **3 / 3** required. No model prompts, archive payloads or output labels were produced. [Both source decisions and scope](../../scripts/replay_inputs/pypi_temporal_source_preflight/README.md)


## LD06/LD12-E220 · Measure scoped exact title knownness on fresh occupation families

On 96 held pairs across 11 families, strict known-owner plus absent abstention is **15.63% / 15.28% / 17.71%** for untouched, KAM and dot. KAM minus dot is **−2.43 [−6.43, +0.75]** points by paired family bootstrap, with a negative difference in all three seed pairs. The strict rate falls from 28–31 calibration pairs per arm to 14–18 held. The exact typed authority solves all 96 pairs and the lexical abstention control solves zero. This comparison uses only exact absence from eight visible bank rows. [Final held scores, thresholds and custody](../../scripts/replay_inputs/onet_knownness_reader/README.md)

## LD00/LD04/LD10-E226 · Time calibrated single-order and mirrored GAP at fixed batch budgets

On the same 384 frozen cases and all seven checkpoints, median warm host time is **20.45 vs 34.79 ms** for one logical request and **87.15 vs 152.43 ms** for eight. Paired median savings are **40.91%** and **42.81%**. All model families meet paired **±5-point** accuracy equivalence at both workloads. Fidelity to the frozen original scores fails at both workloads, with maximum classwise NLL differences of **0.18486–0.36023** against a **0.05-nat** limit. Exact repeats with identical local layouts are independently verified. Keep the timing descriptive and isolate width, physical batch size and row order before retesting the full speed gate. [Measured serving, fidelity and repeat audit](../../scripts/replay_inputs/gap_fixed_batch_serving/README.md)


## LD04/LD10-E055 · Certify strict binary output from a numerical budget

The sum of the two absolute classwise NLL shifts exactly equals absolute signed log-odds drift. Their maximum is between half and all of that drift. A **0.05-nat** bound for both possible classes implies a **0.10** log-odds bound. For an individual score, a strict winner is protected by a score tolerance below its distance to zero, or a classwise loss tolerance below its exact movement to the tie. Either presentation order has the same absolute one-pass centering error. The certificate combines it with a separately bounded serving deviation. [Eleven checked statements and runtime interpretation](../../scripts/replay_inputs/gap_binary_fidelity_lean/README.md)

## LD06/LD12-E237 · Locate the O*NET knownness failure before and after thresholding

The exact held best shared threshold on the original calibration grid solves **19/96**, **48/288** and **51/288** for untouched, KAM and dot. The frozen thresholds solve **15/96**, **44/288** and **51/288**. Even a separate hindsight threshold per pair can solve only **33/96**, **98/288** and **84/288**. The remaining pairs have an incorrect or tied known owner, or the absent view is at least as confident as the known view. Most held failures therefore survive threshold retuning under this fixed score. [On-cluster reproduction, exact interval arithmetic and limits](../../scripts/replay_inputs/onet_threshold_feasibility/README.md)


## LD01/LD05/LD10/LD13-E229 · Match query/key exposure, projection norms, and Flash

The bank-free **10,000,128-parameter** decoder fits all four Q/K cells with the same three paired seeds, **4,883** AdamW steps and **10,000,384** labels per checkpoint. All **84** snapshots pass custody before an independent **256-story** final panel opens. Relative to identity, both nonlinear projections improve held loss by **0.00503 [0.00223, 0.00785]** nats per byte, below the **0.01000** material threshold, and use **17.51%** more measured optimizer-loop time. The key-only secondary improves by **0.00596 [0.00326, 0.00857]** and uses **8.63%** more time. Query-only is **−0.00052 [−0.00302, +0.00192]** and the key-by-query interaction interval spans zero. Keep the key-only signal as a fixed-exposure result and test its dependence on read-time rotation and fitted weights using development data. [Absolute metrics, all ages, and GPU receipts](../../scripts/replay_inputs/tinystories_norm_restored_qk/README.md)


## LD06/LD12-E056 · Verify the exact abstention interval and shared ceiling

If the known owner's rank is uniquely correct, a threshold solves both views precisely on **[max(0, absent confidence), known confidence)**, taking the absent lower bound as zero for a tie. A wrong known rank or nonpositive interval width makes the pair unattainable. Moving any shared threshold to the largest left endpoint among its already covered pairs preserves every covered pair. The adjacent intervals **[0,1)** and **[1,2)** have two individually feasible pairs and a shared maximum of one. [Twenty-six checked statements, exact fixtures, and the finite maximum](../../scripts/replay_inputs/knownness_threshold_lean/README.md)

## LD05/LD08/LD10-E239 · Cross trained weights with read-time geometry

Adding the SiLU key transform to the identity weights increases development loss by **0.06246 [0.05953, 0.06527]** nats per byte. Removing it from the key-trained weights increases loss by **0.08624 [0.08275, 0.08973]**. The train-by-read interaction is **0.14871 [0.14354, 0.15374]**. The two intact systems differ by **−0.00065 [−0.00311, +0.00182]** for identity minus key loss on the reused development data. A one-layer bypass has its largest effect at layer zero, **+0.05785** nats. These are effects of evaluated weight and read-rule combinations at final age. Fresh first-layer-only training is a separate test. [Exact six-endpoint replay and all layer contrasts](../../scripts/replay_inputs/tinystories_key_crossover_compile/README.md#read-time-crossover-on-256-development-stories)

## LD00/LD05/LD10-E240 · Screen compiler fusion against eager key shaping

On a generated L4 optimizer tape, Inductor reduces median warm host time by **6.33%** in five paired blocks. Across eight generated carriers it changes **145** forward words and **265** input-gradient words out of **6,291,456** BF16 values each. Matched update loss and final parameters also differ. Including only the first compiled forward/backward setup gives an optimistic **54.86 s** fit-time projection versus **50.19 s** eager. The candidate misses exact training fidelity and the setup-adjusted speed comparison at this budget. [Generated, fixed-shape timing and matching checks](../../scripts/replay_inputs/tinystories_key_crossover_compile/README.md#generated-compiler-benchmark)


## LD05/LD10-E057 · Verify the gradient through norm-restored directions

For a differentiable activation curve with nonzero input and output norms, the restored map keeps the input norm. Its exact derivative has a radial component equal to the input norm derivative, plus an orthogonal activation derivative scaled by the input-to-activation norm ratio. Their squared norms add. Matching norms can therefore leave different local sensitivities. [Eight Lean statements and 60 SiLU finite-difference checks](../../scripts/replay_inputs/norm_restored_key_gradient_lean/README.md)

## LD05/LD10-E232 · Qualify normalization-side causal edits on generated Llama carriers

Actual checkpoint and RTX execution pass **40** exact stock comparisons, **64** exact earlier pre-arm replays, and all **16** precision cells across the four widths and two fixed blind centers. Maximum retained interaction is **8.87%** before and **8.60%** after normalization. The largest displacement mismatch against the rotated control is **0.386%** and **0.169%**, respectively. The initial source fingerprint failed because two Python versions serialize empty AST fields differently. Exact Transformers source bytes and an explicit field representation authenticate the successful rerun. [Generated evidence and checksum repair](../../scripts/replay_inputs/lambada_final_norm_generated/README.md)

## LD04/LD12-E238 · Check native ReCoRD source capacity at fixed 192-token geometry

The official archive verifies, with **65,709** articles and **100,730** queries in the original training release. On **1,670** reserved development components, **0** pass the full matched natural-frame design against a **24** minimum. Among **218** queries with matched mentions, **215** lack the exact disjoint natural frame and the other three fail final token and shadow guards. Keep held prompts, official validation and test closed. Test a separately registered fixed-token visibility intervention to remove the need for two naturally occurring twin contexts. [Source receipts, generated renderer checks, and capacity stop](../../scripts/replay_inputs/record_content_position_preflight/README.md)

## LD00/LD05/LD10-E244 · Test exact graph replay around the eager optimizer

On L4, both identity and key-only preserve all inspected loss, gradient, parameter and optimizer bits through the generated timing study. The six-block paired median host savings are **5.97%** for identity and **4.91%** for key-only, with six of six favorable blocks. The key-only result misses the fixed **5%** speed gate. Capture costs **88–89 ms**. The independent RTX test keeps the same arithmetic and profiling scope. [Exact checks, paired timing and projection](../../scripts/replay_inputs/tinystories_partial_cuda_graph/README.md)


## LD04/LD05/LD13-E233 · Score full WinoGrande as native suffix continuations

The alternative continuation protocol clears calibration at **76.56%**, versus **58.33%** from the earlier letter-choice protocol on the same disjoint 192 train cases. All **2,534** options on the full **1,267** validation items encode without truncation and share exact target lists within pairs. Untouched/KAM/dot accuracy is **72.14% / 72.32% / 72.17%**. KAM minus dot is **+0.16 [−0.89, +1.19]** points in a paired interval over 821 components. Matched binary NLL favors dot by **0.00926** nats with an interval spanning zero. The data support comparable validation accuracy for the three frozen readers under this native output interface. [Full denominator, likelihood, and independent validation](../../scripts/replay_inputs/winogrande_continuation/README.md)

## LD00/LD05/LD10-E246 · Cross-check CUDA graph replay on RTX hardware

The same generated body and exact-state checks on RTX preserve all inspected bits for both key-only and identity attention. Both pass the **5%** gate, with measured paired median host savings **40.26%** key-only and **36.40%** identity. Median 32-update key-only host time is **144.10 → 86.07 ms**, including source staging and eager AdamW. Both devices reproduce exactness for the checked trajectory. Report the distinct within-device timing outcomes. [Exact RTX receipts and the L4 comparison](../../scripts/replay_inputs/tinystories_partial_cuda_graph_rtx/README.md)


## LD05/LD10-E241 · Test the crossed interaction on both sides of final RMSNorm

In the reused **256** passages, post-normalization removal raises true joint-view word loss by **0.23493 [0.17093, 0.30090]** nats versus the rotated edit and reduces exact output from **65.63% to 60.94%**. Pre-normalization removal with gain frozen gives **0.22975 [0.16825, 0.29341]**, and the stock recomputed-gain version gives **0.21077**. Recomputing gain attenuates the pre-normalization comparison by **0.01898** nats. Post-normalization pooled movement matches within **0.00921%**. Pre-normalization pooled movement mismatches are larger and meet the **10%** bound. The scorer first reproduces **2,560** raw historical no-ops against both old references and **4,096** earlier arm rows. This is fixed-cohort causal evidence for the untouched model. [Exact parity, matched displacement, and all effects](../../scripts/replay_inputs/lambada_normalization_causal/README.md)

## LD00/LD04/LD10-E236 · Isolate GAP numerical drift by physical cardinality

All **768** original score pairs are exact within each of three checkpoints. Replaying complete groups at B1 or B16 changes BF16 scores and breaks the **0.05-nat** max binary NLL tolerance. A same-peer row rotation and the exact full-only assembly preserve all score bits. Auxiliary mask removal alone saves only **0.346–0.405%** median host time. Each mirrored pair has the same original width bucket, giving zero eligible width promotions. Test inter-batch peer changes and saturated regrouping at fixed historical cardinality separately. [One-factor source, exact timing and serialization repair](../../scripts/replay_inputs/gap_bf16_layout_isolation/README.md)

## LD04/LD12-E245 · Keep the native ReCoRD carrier fixed while changing visible evidence

A new fixed-token design gives **132** eligible development components where two equal six-token neighborhoods touch the same answer mention. It preserves carrier tokens, candidates and positions while toggling visibility. Generated tests verify no-op and future-token parity. Both semantic reviewers receive independently randomized versions of **72** eligible groups. Both independent reviewers complete every presentation. Only **3/72** groups meet all rules, below the registered **24**. The six-token cue omission removes unique support for both reviewers on **15/72**; the intact and sham conditions pass independently on **54/72** and **53/72**. The source stops before held or model work. [Generated controls](../../scripts/replay_inputs/record_fixed_carrier_visibility/README.md) · [Double-blind development disposition](../../scripts/replay_inputs/record_fixed_carrier_visibility/DEVELOPMENT_REVIEW.md)


## LD05/LD10-E058 and E251 · Interpolate toward nonlinear keys from an exact identity

An interpolated key restored to its original norm moves by at most **twice the scalar magnitude times the original-to-transformed key distance**. Cauchy–Schwarz converts the bound into score error for a fixed query. Adding two key bounds gives a strict winner certificate. The generated direction gate and an equally parameterized temperature control preserve every tested BF16 signed-zero key bit at initialization, keep the exact tiny-model attention output, and both have nonzero scalar gradients. Native optimization and transfer are separate measurements. [Lean margin guard](../../scripts/replay_inputs/guarded_key_blend_lean/README.md) · [Generated parameter and derivative comparison](../../scripts/replay_inputs/gated_key_direction_fixture/README.md)

## LD06/LD12-E247 · Qualify retained release sources with independent publishers

Eight official crates.io category pages and **57** current owner lookups yield **22** connected owner and repository components against **24** required. All **65** requests complete in **80.52 seconds**, using **82,086** metadata bytes. The source stops before release records. Preserve the floor and broaden the rank envelope in a separate source pass. [Official source, study roster criteria, and count-only stop](../../scripts/replay_inputs/crates_retained_release_identity_stop/README.md)


## LD01/LD05/LD12/LD13-E243 and E249 · Freeze independent WikiText byte windows before fitting

The original fixed selected window triggers an exact overlap stop. A separately registered selection counts all aligned archive windows before splitting roles and excludes **46,618 / 2,079,966** candidate occurrences that repeat or match the prior archive. The new roles include **160,000** training windows across 1,109 article components and **256** independent article components per scoring role. Held bytes stay closed. Separately generated L4 throughput is **214,117 / 207,505 / 193,964** labels/s for identity, first-layer key shaping and all-layer key shaping. The unchanged training comparator fits all three arms at both fixed exposure and the registered optimizer-time budget. [Scope, complete source counts and generated admission](../../scripts/replay_inputs/wikitext_key_direction_source/README.md)

## LD06/LD12-E250 · Keep publisher identity and history transport as separate gates

The lower-rank category scope qualifies **52** owner/repository components and freezes **18** representatives per role. The first dual-history pass reaches an official response with **671,163** announced sparse-index bytes against its locked **524,288** cap. The collector reads zero bytes from that response and stops before any typed history adjudication. Preserve the source-partition decision and authenticate the same identities under a separate fresh transport envelope. [Count-only metadata, exact transport guard and limit](../../scripts/replay_inputs/crates_lower_rank_transport_stop/README.md)

## LD05/LD10-E251 · Verify full-size generated BF16 training and measure active gate cost

At the tested 10M-parameter, B16 by T128 Flash shape on L4, both zero-initialized gates reproduce the baseline's BF16 output, Q/K/V and all **34** original gradient tensors bit for bit. All six added scalar gradients are nonzero at initialization and in the fixed active presets. Active direction control preserves key norms within **0.174%** and changes key angles. Direction and temperature add **13.42%** and **4.41%** to median generated update wall time. Use matched time as well as matched exposure for any native quality fit. [Frozen protocol, six timing blocks and exact controls](../../scripts/replay_inputs/gated_key_direction_l4/README.md)

## LD06/LD12-E253 · Complete retained dual-clock source qualification

The original lower-rank roster and **36/36** current owners authenticate before fresh histories are opened. All **216** requests complete without retries. Calibration has **15 changed / 30 stable** pairs and held has **18 changed / 27 stable** pairs. Both roles pass the frozen component and age-bin constraints. Preserve the role split when defining typed event retrieval and exact lexical baselines. [Scope, all split counts and replay](../../scripts/replay_inputs/crates_retained_history_qualification/README.md)

## LD01/LD05/LD12/LD13-E249 · Replicate key shaping at equal bytes and equal optimizer time

The audit verifies **63** fixed-age and **nine** timed checkpoints across three paired seeds. On **256** independent held articles, all-layer shaping increases fixed-exposure NLL by **0.00293 [0.00036, 0.00551]** nats/byte, and first-layer shaping increases matched-time NLL by **0.00738 [0.00407, 0.01061]**. At matched time, byte perplexity is **3.879 / 3.908 / 3.918** for identity / first-layer / all-layer shaping. Both superiority gates miss. The first-layer arm meets its separate noninferiority margin against all-layer shaping. Retain identity as the native language-modeling control and inspect predictive sensitivity on development only before allocating further fits. [Exact split, hardware receipts and bootstrap intervals](../../scripts/replay_inputs/wikitext_key_direction_replication/README.md)

## LD00/LD05/LD10-E059 · Certify the omitted attention mass under key drift

For a fixed causal row, the omitted-to-kept odds growth is at most **exp(omitted upper score shift − retained lower score shift)**. Constant shifts in the two groups attain that bound. The group-specific norm-restored key displacement bound yields a verifiable mass ceiling and a certificate on fixed-value read error. The generated safety fixture checks **768** rows, with a 0.10 cap certifying **110**. Real shortlist acceptance and end-to-end timing require separate measurements. [Twelve Lean statements, sharpness, and generated replay](../../scripts/replay_inputs/guarded_key_shortlist_lean/README.md)

## LD06/LD12/LD13-E256 · Separate retrieving an archived release from applying its cutoff

Across **45** qualified held pairs, the fixed exact cutoff reader returns the correct version at both dates and under both evidence orders on **26/45** BM25 top-16 versus **43/45** top-64 pairs. The gain is **37.78 [21.28, 58.14]** points over eight donor dyads. The full typed table solves **45/45**. The cutoff-blind control solves **14/45** and none of the **18** changed pairs. SemVer ranking with a correct cutoff solves **42/45**, including three disagreements with event-time ranking. All cutoff errors at both BM25 depths coincide with missing the gold row. [Held cuts, source scope, and independent aggregate check](../../scripts/replay_inputs/crates_temporal_cutoff_benchmark/README.md)

## LD00/LD04/LD13-E248 and E255 · Preserve exact scores at fixed batch size and grade the timed presentation

Regrouping **752** changed-peer views preserves all **768** historical view bits at fixed physical shape for each of three checkpoints. One presentation per request raises median saturated throughput from about **50 to 95 requests/s**. The independent grade finds calibrated hashed one-view accuracy lower by **3.91 / 5.21 / 3.65** points for untouched, KAM and dot, with every paired 90% interval extending below the **−5-point** equivalence boundary. Binary NLL also rises in all three. Keep numerical fidelity and presentation policy as distinct decisions. Analyze the original balanced assignment and the timed hash without changing either. [Exactness, timing and paired quality](../../scripts/replay_inputs/gap_fixed_cardinality_quality/README.md)

## LD04/LD12/LD13-E252 · Qualify and calibrate the ordinary OpenBookQA readout

Exact Main and Additional joins retain the **500-question** official test. Source grouping yields **358** disjoint publisher development questions. Untouched Llama scores **272/358** on RTX. Conditional four-letter NLL is **0.89596**, and both competence criteria pass. Full-test inference awaits release of the frozen held prompts. [Counts, original source scope, and isolated development grade](../../scripts/replay_inputs/openbookqa_source_and_development/README.md)

## LD05/LD08/LD10-E257 · Probe trained key use and local predictive sensitivity

Across **27** fixed checkpoints, the late-minus-initial directional NLL advantage versus matched random rotation is **+0.000051 [−0.000335, +0.000421]** on the reused WikiText development subset. It misses **0.001**. All **18** BF16 radius-stability checks miss. Bypassing the trained layer-zero key map raises terminal NLL by **0.06189** and **0.05885** nats in the two active fits and has zero effect in identity. Test precision before interpreting the local curvature estimates. [Authenticated interventions, finite-radius TV and KL, and generated Fisher](../../scripts/replay_inputs/wikitext_key_direction_fisher/README.md)

## LD00/LD10-E258 · Preserve the expert adjoint's floating-point order

The stable-slot Triton accumulator reproduces the stock GPU gradient and an independent serial oracle under four collision layouts. All eight generated L4 training cells preserve routes, logits, gradients, parameters and AdamW bits through the checked trajectory. Paired graph update time falls **34.06–43.95%** including input staging. The speedup applies to the pinned K1 value shape and FP32 master values. Test another GPU and a longer trajectory against widened dot before a wider training efficiency claim. [Exact kernel scope and timings](../../scripts/replay_inputs/expert_fixed_order_backward/README.md)

## LD04/LD13-E260 · Separate the cost of one view from the realized assignment

On the same fixed GAP outcomes, fair expected calibrated accuracy trails pooling by **2.21 / 4.17 / 3.39 points**. The later hash gives 201 mirrored requests. That amount of imbalance shifts equal-reader expected accuracy by about **0.14 points**, while its realized accuracy is about **1.00 point** below unconditioned fair expectation. The earlier balanced assignment is **1.78 points** above fair expectation. Exact single-reader laws and all inherited semantic grades independently replay. [Finite-panel laws and shared assignment effects](../../scripts/replay_inputs/gap_orientation_randomization/README.md)

## LD04/LD12-E264 · Establish a natural clue and distractor pair on development

Exact token geometry, normalized option overlap, and unique author-book donors yield **58** independent OpenBookQA development components. Both blind reviewers accept the originating fact and matched distractor in **28/48** cases, clearing the **24** floor. Register a source-only held capacity check with every reviewed development clue excluded before new model work. [Source and agreement counts](../../scripts/replay_inputs/openbookqa_clue_feasibility/README.md)

## LD00/LD10-E263 · Replicate the exact expert adjoint on RTX

Repeating the entire L4 workload on RTX retains all K1 state bits in all **eight** cells. Paired wall savings are **38.18–43.53%** at width 48 and **48.74–52.45%** at width 80. Each device independently passes strict arithmetic and timing criteria. A longer K1 trajectory and same-node widened-dot comparison remain open. [Matched RTX protocol and result](../../scripts/replay_inputs/expert_fixed_order_backward/README.md#rtx-pro-6000-replication)

## LD05/LD08/LD10-E262 · Isolate key endpoint rounding in the Fisher estimate

For final first-layer shaping, direct FP32 Fisher is **0.009046**. The rounded-endpoint FP32 scorer estimates **0.009077 / 0.009364** at 0.05 / 0.025 radians. Native BF16 Flash gives **0.018090 / 0.036212**. FP32 passes the two-scale criterion for all three seeds and both directions, with and without the same key quantization. Native fails all six cases. The residual difference combines the native precision stack and reference-path change. Test where downstream quantization adds an apparent sensitivity floor. [Exact derivative, rounded control and native lane](../../scripts/replay_inputs/wikitext_key_fisher_precision/README.md)

## LD04/LD13-E060 · Prove how balanced answer order changes fixed-panel expectations

The absolute fair one-view gap on a strict binary case is **one half** exactly when its two orientations disagree in correctness, with ties counted as errors. Averaging yields a bound by half the disagreement fraction. A common mirror quota shifts the mean by the quota imbalance times the mean signed orientation response. Fixed quotas couple cases across readers even where their sensitive cases are disjoint. The exact-rational checks include **39,366** shared-assignment covariance calculations. [Ten Lean statements and exact replay](../../scripts/replay_inputs/finite_answer_orientation_lean/README.md)

## LD04/LD12-E267 · Check independent held capacity for matched science clues

With every shared development component and all **96** previously reviewed facts excluded, **47** held groups admit a natural matched donor and **46** can simultaneously obtain distinct donors. The required floor is **96**. The label-free source gate stops before held reviews or model work. Keep the development-positive scope and seek a larger annotated science source for independent causal evidence. [Source exclusions and held capacity](../../scripts/replay_inputs/openbookqa_held_clue_capacity/README.md)

## LD05/LD08/LD10-E061 · Verify the even and odd finite-logit quadratic decomposition

Under frozen class probabilities, the mean normalized quadratic of two opposite perturbations is exactly the sum of the central-secant variance and the even midpoint variance. If every midpoint displacement is bounded by **t²B**, its radius-normalized variance is at most **t²B²**, with equality attained by two equally weighted opposite shifts. A common shift contributes zero, and a fixed nonuniform midpoint can yield a fourfold increase at half radius. The proof scopes the diagnostic to the quadratic term. [Ten new Lean statements and exact rational verification](../../scripts/replay_inputs/fisher_even_odd_lean/README.md)

## LD00/LD10-E265 · Measure exact K1 optimizer updates against widened dot

Three new seeds complete **1,024** graph updates per arm at both widths. Matched K1 checks preserve every inspected parameter, gradient, route, logit and optimizer bit. The fixed backward saves **26.92–32.84%** of stock K1 wall time at width 48 and **35.52–41.79%** at width 80. Its same-node time is still **1.439× / 1.384×** widened dot at the two widths. The separate local and HPG audits agree exactly. [Paired clocks, matched labels and exact checks](../../scripts/replay_inputs/expert_fixed_order_long/README.md)

## LD00/LD10-E271 · Vary expert shape and routing concentration

All **48** generated operator cells match stock and an ordered FP32 CPU oracle bit for bit. **29/48** meet the 10% speed criterion. The fixed fold saves at least **33%** on the tested hot layouts. Some diverse shapes slow down by as much as **54.47%**. Keep shape and route-occupancy comparisons explicit when choosing an execution path. [Exact tensor grid and timings](../../scripts/replay_inputs/expert_operator_shape_sweep/README.md)

## LD05/LD08/LD10-E269 · Isolate final-logit and first-layer output rounding

On the fixed WikiText development subset, rounding final logits in the common FP32 scaffold recovers **72.9% / 63.9%** of the shaping direction's mean native central Fisher gap at the two radii. It passes the signed two-radius criterion in **two of three** seeds for shaping and only **one** for the random direction. First-layer attention-output rounding alone passes neither direction. The joint two-direction gate misses, and the half-angle native midpoint term retains a large residual. [Matched factorial levels and exact E262 replay](../../scripts/replay_inputs/wikitext_fisher_downstream_rounding/README.md)

## LD05/LD08/LD10-E277 · Replicate the terminal-rounding diagnostic across two corpora

Six matched all-layer key-shaping checkpoints reproduce their original development aggregates exactly. Final-logit casting clears both signed recovery checks on **3/3 seeds in each corpus**, for both directions. The shaping-direction point means recover **80.9% / 75.2%** of the native central gap on WikiText and **80.9% / 62.0%** on TinyStories at 0.05 / 0.025 radians. The native midpoint remains substantially larger. Use the native terminal-head inputs to separate output casting from precision changes upstream. [Cross-corpus protocol, checked aggregates and independent verification](../../scripts/replay_inputs/fisher_rounding_cross_corpus/README.md)

## LD00/LD10/LD13-E274 · Verify an exact static dispatch on two GPUs

The policy selects four shapes frozen by the earlier L4 discovery. Both GPUs preserve stock bits in **66/66** generated cells and pass dynamic-input graph replay at all eleven shapes. For complete eager forward/backward operator calls, dispatch-inclusive throughput gains are **71.9% / 31.3%** on L4 and **62.7% / 32.4%** on RTX PRO 6000 at 50% / 25% eligible calls. Each GPU passes isolated and p95 guards. End-to-end gain depends on the eligible call share of the training workload. [Two-device clocks, safety scope and replay](../../scripts/replay_inputs/expert_static_shape_dispatch/README.md)

## LD03/LD10/LD11-E062 · Verify when odd walks identify additive latents

Each observed additive edge reverses the difference between two candidate latent representations. Over a field where two is invertible, an odd closed walk forces zero difference at its starting vertex and then at every reachable vertex. A constructive sign gauge leaves all sums unchanged on a bipartition. Real per-edge errors bounded by **ε** give an anchor error of at most **Lε/2** and add at most **dε** after a further d-edge walk. A triangle attains the anchor bound. All **17** Lean statements compile with warnings treated as errors, alongside independent exhaustive checks on **1,163** loopless graphs. The neural curriculum comparison tests a separate acquisition question. [Proof and exact replay](../../scripts/replay_inputs/modular_odd_walk_lean/README.md) · [Worked graph lab](https://www.raulv.dev/KAM/supports.html#additive-observations)

## LD05/LD08/LD10-E063 · Verify how rounded scalar secants depend on radius

On a uniform grid with common endpoint phase, the normalized signed secant has mean **v** and second moment **v² + Δ²r(1−r)/(4t²)**, where r is the fractional spread in bins. When both endpoints are within one bin width of each other, the raw second moment is **Δ|v|/(2t)**, so halving t doubles it. The exact tick count and nine Lean statements verify this scalar model. A coupled-class fixture shows how identical scalar moments can yield different centered predictive sensitivity. [Checked derivation and 24,220 phase checks](../../scripts/replay_inputs/uniform_quantized_secant_lean/README.md)

## LD04/LD12/LD13-E281 · Check independent proof-and-distractor capacity on EntailmentBank

The official Task 2 test contains **77** strict two-premise rows with two named distractors. Shared publisher IDs, exact questions, hypotheses or full gold sets leave **66** test-only eligible components. Adding any shared gold leaf leaves **28**, and including every shown context fact connects all **1,840** rows. The prespecified full-context gate leaves **0/24** and stops. The supplied question-and-answer hypotheses measure proof composition. Archive-specific license remains unresolved. [Source provenance, narrower sensitivity and independent replay](../../scripts/replay_inputs/entailmentbank_source_audit/README.md)

## LD04/LD12/LD13-E270 · Qualify SciQ source capacity for matched natural clues

The original publisher validation and test roles each retain **1,000** questions for ordinary four-choice scoring. With anonymous options, an exact token-geometry and lexical-overlap matcher qualifies **463 / 482** independent validation/test components with distinct donor components, above **48 / 96**. An exact-reject shortcut reproduces the complete aggregate byte for byte. The conventional benchmark stays intact and the structural match goes to a separately blinded development review. [Role custody and reproducible counts](../../scripts/replay_inputs/sciq_source_capacity/README.md)

## LD04/LD12-E283 · Audit native SciTail entailment and neutral premise pairs

The official **27,026** rows yield **25** test-exclusive components with **31** strict premise pairs under the fixed length and lexical-overlap conditions. Internal source capacity passes the 24-component floor. Excluding all publisher-marked SciQ ancestry leaves **10** components and **12** pairs, below the same threshold for an independent science replication. The supplied hypothesis includes its original answer. [Exact source lineage, publisher label joins and replay](../../scripts/replay_inputs/scitail_source_capacity/README.md)

## LD04/LD12/LD13-E286 · Test whether structurally matched SciQ clues carry the right evidence

Two independent blinded agent reviews each score **96** shuffled development presentations. Both accept the complete genuine-clue criteria in **10/48** pairs and the donor criteria in **16/48** pairs. Both conditions pass in **4/48**, below **24**. The held evidence roles stay closed. Test whether the original full author passage gives a stronger native evidence unit in a disjoint development follow-up. [Agreement, frozen rubric and exact grade](../../scripts/replay_inputs/sciq_blind_development/README.md)

## LD05/LD08/LD10-E278 · Isolate final casting at the actual terminal operands

Using the same native hidden stream and literal BF16 matrix operands, preserve the last projection's FP32 output. This removes **73.86–80.92%** of the native shaping-direction midpoint gap at 0.025 radians across six development fits. All six pass bounded localization and none meet the exact BF16 recast criterion. At most **0.01374%** of scored bit patterns differ on recast. [Arithmetic budgets and independent checks](../../scripts/replay_inputs/fisher_native_terminal_rounding/README.md)

## LD05/LD08/LD10-E285 · Predict the measured cast contribution from local quantization phases

On the exact prior terminal checkpoints, both uniform phase models explain the magnitude of the shaping-direction even midpoint cast increment at both radii in **3/3** seeds per corpus. Both models miss the separate central cross-corpus gate, passing **2/3** TinyStories and **0/3** WikiText seeds. These models address the named cast contribution, with observed probabilities held fixed. [Exact coupling models, B16 replay and seed results](../../scripts/replay_inputs/fisher_rounding_phase_covariance/README.md)

## LD00/LD10/LD13-E284 · Profile the remaining complete optimizer gap

Fresh exact training compares stock and fixed K1 with widened dot on the same L4. Outside profiling, fixed K1 requires **1.488× / 1.431×** widened-dot time at widths 48 / 80. Separate graph-replay traces measure **+266 / +459 µs** from fixed expert fold kernels and **+137 / +143 µs** of sort/search activity versus widened dot. Explicit host-marker parsing repairs the original trace qualification stop without changing the matched experiment. Prioritize exact packing and the two expert folds. [Paired clocks, activity scopes and replay](../../scripts/replay_inputs/expert_full_optimizer_profile/README.md)

## LD03/LD11-E272 · Change the order while keeping modular exposure fixed

Across 24 fits and six paired seeds, the prime-61 observation-certificate schedule changes early strict development accuracy by **+3.91 [−2.31, +10.48]** points for K1 and **−5.06 [−13.45, +2.34]** for widened dot. The early architecture-by-order interaction is **+8.97 [+3.36, +14.18]** points. Both architecture-specific primary gates miss. At the final age the interaction interval crosses zero, and the Fourier competence gate qualifies no seed block. [Exact exposure, clocks and decisions](../../scripts/replay_inputs/modular_order_only_curriculum/README.md)

## LD08/LD10/LD12-E064 · Verify finite ridge refits after moving a feature

Moving one observed feature row has an exact effect on the ridge weight given the original residual, the displacement and the new positive-regularized Gram system. The Lean proof verifies positive definiteness when replacing an actual observed row. Changes strictly after a cutoff preserve its unique solution when every supplied in-prefix feature and label stays fixed. The ten checks cover fixed finite ridge refits. [Lean source and independent rational checks](../../scripts/replay_inputs/prefix_ridge_feature_drift_lean/README.md)

## LD04/LD12-E287 · Try complete publisher paragraphs under the same evidence constraints

Exclude all **48** previous development targets and donor components. Of **1,000** official validation rows, **770** encounter a complete displayed option in the full support under ordered exclusion. Only **8** of **1,508** lexical-matched edges meet every geometry condition. The maximum matching is **4**, against a floor of **48**. The complete-passage causal design stops before new review packets. [Exact attrition and replay](../../scripts/replay_inputs/sciq_complete_passage_source/README.md)

## LD04/LD12/LD13-E289 · Measure lexical signal on native SciTail development

On **760** source-exclusive development rows, fixed Jaccard reaches **67.6%** balanced accuracy and a premise-only baseline **57.1%**, against **50.0%** train-majority. On **13** strict pairs across ten components, fixed Jaccard and the trained lexical contrast both reach **76.9%** with half-credit ties. The fit improves NLL from **0.649 to 0.543**, with the paired interval for the difference spanning zero. Training fits and calibrates every arm. [Corrected diagnostic, two exact replays and uncertainty](../../scripts/replay_inputs/scitail_lexical_development/README.md)

## LD04/LD12/LD13-E291 · Measure literal answer availability in full SciQ validation

With the official support visible, the unique literal rule answers **750/1,000** questions and gets **749** right. Full-denominator accuracy is **74.9% [72.2%, 77.7%]**, and conditional accuracy is **99.87%**. A question-only Jaccard rule answers **80** and has **32** correct across the same full denominator. This diagnostic measures access to literal answer evidence. Explicitly retain literal and inferred evidence strata for future evaluations. [Coverage, accuracy and exact source scope](../../scripts/replay_inputs/sciq_lexical_development/README.md)

## LD00/LD10/LD13-E279 · Pack integer routes before the original ordered sum

All **16** matched L4 cells preserve forward and backward bits. The tiled path saves **39.0–46.1% / 31.0–48.7%** of generated eager operator time against the existing stable int64 implementation at widths 48 / 80. These shapes and a partial-tile neighbor qualify for a training follow-up. The 512-slot shape does not beat stock. An x86 fixture retry changes only the runtime-specific input commitment, and all 16 GPU inputs match it. [Controls, clock ranges and replay](../../scripts/replay_inputs/expert_tiled_route_packing/README.md)

## LD00/LD10-E292 and E065 · Omit exact zeros without changing fold order

The last bank has **97.92% / 98.75%** zero gradient rows at widths 48 / 80 and the earlier bank is dense. All four seed-width cells preserve the audited optimizer state. Masking only the final bank saves **7.68–10.26%** end to end versus fixed. Masking both saves **6.54–10.17%**. Both miss the full 10% gate while keeping the original sort size. The separate 23-statement Lean audit proves stable signed-zero omission in the finite gradual-underflow model with positive-zero initialization. [Complete L4 comparison](../../scripts/replay_inputs/expert_zero_cotangent_graph/README.md) · [Formal model](../../scripts/replay_inputs/expert_zero_cotangent_lean/README.md)

## LD06/LD12-E293/E295/E296 · Qualify retained-release clock sources for CRAN

The first current package DESCRIPTION has an explicit UTC publication date. The per-package archive index fails response admission before body access. The first official action-log HEAD separately stops for an absent MIME field. A frozen follow-up obtains two exact matching strong representation pins for **2,340,748** advertised bytes despite the optional field's absence. Action bodies, native rows and qualified cutoff pairs remain at zero across these checks. [Direct archive stop](../../scripts/replay_inputs/cran_release_clock_scout/README.md) · [Initial action headers](../../scripts/replay_inputs/cran_action_head_scout/README.md) · [Exact HEAD recheck](../../scripts/replay_inputs/cran_action_head_recheck/README.md)

## LD08/LD10/LD12-E066 · Decompose finite squared risk by available information

The risk difference between a coarse prediction and the fine conditional mean equals the expected squared displacement between them. This nonnegative difference vanishes exactly on agreement in every positive-mass fine class. A controlled example gives both learners a gain from **2 to 1** while the bank clamp changes no risk and the architecture interaction is zero. A separate latent-law change reverses a fixed predictor's risk from **0.75** to **1.75** against an unchanged baseline of **1**, even though the optimal within-law risk is **0.75** in both. Lean verifies **25** statements. [Proof and exact replay](../../scripts/replay_inputs/finite_prefix_prediction_risk_lean/README.md) · [Interactive transfer example](https://www.raulv.dev/KAM/supports.html#adaptive-transfer-risk)

## LD04/LD12/LD13-E297 · Audit evidence-composition pairs in native eQASC development

At a fixed question and answer, **50** valid–invalid pairs across **45** questions share one fact and match both token orders. All **926** questions form one connected component on the complete retrieved inventory, with overlap with both earlier science sources. The narrower displayed-only analysis gives **39** pairs and **35** independent components after exclusions, of which only **three** hold the second fact fixed against the required six. The development source gate stops before model scoring. [Source license, exact counts and independent replay](../../scripts/replay_inputs/eqasc_chain_source/README_E297.md)

## LD01/LD12-E290 · Fit a persistent bank jointly with a causal prefix ridge solve

All twenty matched fits complete 1,536 updates. Adaptive minus static late development nMSE rises **+0.24948 [+0.1626, +0.3015]** for KAM and **+0.25796 [+0.1261, +0.3700]** for widened dot. Each fitted adaptive arm is worse in five of five seeds. No seed pair satisfies the joint gate, and both held domains remain closed. Independent generated fixtures verify causal cutoff, reset, and the numerical prefix solve. [Verified fit, error and timing records](../../scripts/replay_inputs/joint_prefix_ridge_development/README.md)

## LD06/LD12-E299 · Authenticate native CRAN publication action records

Two exact native reads agree byte for byte. The inert source has **228,332** action rows, including **211,186** publish observations. All publish clocks are civil with no explicit offset. A conservative −12 to +14 hour offset band leaves **5 / 34 / 0** typed observations of uncertain side at the three fixed UTC boundaries. Current and archived exact version membership remain a separate gate. [Native clock schema, counts and verification](../../scripts/replay_inputs/cran_action_clock_census/README.md)

## LD04/LD12/LD13-E300 · Audit literal rationale replacement on SciFact

Of the **300** previously scored development claims, **104** across **83** components are independent of publisher train under exact claim, cited-document and evidence identity checks. Among the train-clean subset, five units have identical-token-width rationale and candidate control slots, and none admits the mandatory exact common donor. This stops the literal substitution. The historical development evaluation can still report the separate official sentence-rationale metrics with blind selection. [Native source counts, stops and metric definitions](../../scripts/replay_inputs/scifact_literal_rationale_source/README_E300.md)

## LD00/LD10/LD13-E294 · Measure tiled route packing through fused AdamW

Both route sizes retain bitwise agreement at **27** audit points per width and seed across **1,024** graph updates. Tiled packing saves **9.93–10.28%** at width 48 and **5.65–6.22%** at width 80 against stable int64. The 10% two-seed gate misses both widths. The tiled bank still takes about **30–32%** more optimizer wall time than widened dot. [Full clock, p95 and exactness](../../scripts/replay_inputs/expert_tiled_optimizer_graph/README.md)

## LD00/LD10-E298 · Fold only the original final-position gradient slots

The conditioned objective and the tokenwise head restrict the last-bank adjoint to **256** of the **12,288 / 20,480** value slots. Physical and indexed selection both preserve the audited optimizer state. Indexed yields **6.29–10.38%** median wall savings versus the full stable sort and **2.25–4.27%** versus zero-sentinel omission. The p95 decreases in all four indexed cells against the sentinel, and neither arm passes the registered joint speed gate. [Exact objective-boundary checks and full training latency](../../scripts/replay_inputs/expert_terminal_position_graph/README.md)

## LD06/LD12-E302 · Join retained CRAN versions to bounded publication clocks

All 15 current descriptions and full archive filename lists repeat exactly. The eight prespecified family representatives provide **777** retained raw versions, with **765** single observed clocks, **11** missing and **1** conflicting. Development has **2** certified changes and **0** stable controls. The held source role has **1** change and **3** controlled stable cases. Both roles miss the independent two-per-class floor. [Exact source and classification receipt](../../scripts/replay_inputs/cran_retained_clock_join/README.md)

## LD04/LD13-E304 · Report standard SciFact evidence metrics on the original development set

A shared BM25 rationale selector gives sentence-plus-label F1 **15.10 KAM**, **15.19 dot**, and **15.63 untouched**. The matched **−0.087 [−0.835, +0.762]** F1-point difference spans zero. Both CPU replays preserve every metric and prediction commitment. Two graders agree on all **168** precision, recall and F1 calculations. The historical reader and document pool stay fixed. [Complete standard metrics](../../scripts/replay_inputs/scifact_standard_rationale/README.md)

## LD01/LD08/LD12-E303 · Isolate feature geometry from prior and regularization

All 20 frozen E290 development endpoints replay exactly before two new generated roles open. Calibration selects **infinity** for both adaptive architectures and the blind scalar basis, and **0.25** for the true teacher basis. The teacher's late nMSE decreases from **0.56479 to 0.15225** with genuine prefix labels and rises to **1.17188** with donor labels. Calibration-only affine-coordinate orthogonal rotation followed by the teacher prior moves the fixed-regularizer learned scores by under **0.00036**. With the learned prior correctly co-rotated, predictions differ by at most **3.72 × 10⁻¹⁵**. Both original held roles stay sealed. Follow-up tests supervised decodability at the four-coordinate output and the earlier 32-dimensional state. [Matched assessment and public verifier](../../scripts/replay_inputs/frozen_prefix_ridge_diagnostic/README.md)

## LD06/LD12-E305 · Expand independent retained membership with official bulk metadata

Duplicate exact reads yield **25,898** current filenames and **184,421** archive filename rows. After excluding prior name groups, fixed membership selection seals **32 / 32** new development and held source groups. Twelve exact matches to the independent direct-route controls corroborate the bulk identities. The next phase joins publication events on this frozen roster using the inherited bounded-clock rule. [Source methods and exact verification](../../scripts/replay_inputs/cran_bulk_membership/README.md)

## LD00/LD10-E306 and E067 · Compose exact expert updates under a terminal loss

The full L4 optimizer composition saves **13.71–16.64%** against stable int64 and **41.26–50.40%** against stock KAM with **31** exact audit points per seed and width. The wider context improves by **3.36–3.49%** over indexed final alone and misses its 5% branch gate. The combined path remains **21.2–24.3%** slower than widened dot. The separate Lean proof verifies zero derivative in omitted rows under the selected-row objective and a row-separable suffix. It gives two explicit failures under earlier row mixing and under an auxiliary loss. [Matched timing](../../scripts/replay_inputs/expert_combined_optimizer_graph/README.md) · [Dependency proof](../../scripts/replay_inputs/expert_terminal_dependency_lean/README.md) · [Course derivation and timing plot](https://www.raulv.dev/KAM/attention.html#terminal-loss-gradient)

## LD06/LD12-E307 · Qualify a wider independent CRAN cutoff source

All **503** exact retained raw versions join one usable action each on the frozen membership roster. Development yields **12 changed / 9 controlled stable** groups and the held source role yields **4 changed / 13 controlled stable**. Both clear the two-per-class source floor. The remaining uncertified endpoints had no possibly eligible retained version under the fixed rule. The small changed cohort supports control corroboration. Future execution should freeze development baselines and retain separate held custody. [Verified source gate and clock diagnostics](../../scripts/replay_inputs/cran_broad_clock_join/README.md)

## LD01/LD08/LD12-E068 · Establish the minimum affine risk for the balanced cue teacher

At fixed history and scalars, two sign products contribute orthogonal terms to the target. Under the registered fair current cue law the optimal conditional affine prediction is zero and its squared risk is the sum of the two squared product coefficients. Including both product features realizes zero noiseless error. The proof also gives the exact risk when one cue is hidden. Lean verifies **14** statements and the independent rational check covers all 16 sign assignments per full comparison. [Proof, interpretation and replay](../../scripts/replay_inputs/signed_teacher_risk_lean/README.md)

## LD06/LD12-E309 and E069 · Measure retained version lookup and prove the interval certificate

Both exact typed full-bank solvers get **42/42** cutoff answers on 21 development pairs. The latest-publication control gets **41/42** with one interval-overlap abstention. The cutoff-blind and current-version guesses each get **6/42**. At eight rows, BM25 recovers both answers for **5/12 changed** and **7/9 stable** pairs. It misses the changed floor of eight, and held text scoring stays closed. The exact name plus fixed hash comparator reaches **18/21** paired answer presence. The Lean certificate establishes when bounded publication clocks imply the same largest eligible rank, including correlated clocks with attainable marginal bounds. [Development baselines](../../scripts/replay_inputs/cran_cutoff_development/README.md) · [15 checked statements](../../scripts/replay_inputs/temporal_interval_certificate_lean/README.md)

## LD04/LD13-E311 · Gate matched native ROPES context swaps

The original 1,688-question development archive gives **46** same-background, same-question opposite-answer pairs. Eight pairs across two exact source components survive exclusions, and none meets the fixed answer-echo gate. The same-situation lane yields no native same-question swaps. A **447-question / seven-component** exact-source-clean cohort remains available as a sensitivity for ordinary author EM and word-F1 evaluation. No reader is run for this source audit. [Independent source checks and alternate task scope](../../scripts/replay_inputs/ropes_context_swap_source/README_E311.md)

## LD04/LD05/LD06-E301 · Cross contextual query/key shaping with a learned bank

Thirty matched fits begin from bitwise-identical FP32 and BF16 outputs and complete 2,048 updates each. No paired seed reaches the designated 75% first-bit and 35% complete-quartet competence targets. In all final cells the query-only means remain 50% by construction. Keep held outcomes sealed. Test scoped value-access interventions at the current fixed checkpoint before reworking the architecture. [Score and source verification](../../scripts/replay_inputs/contextual_qk_bank_development/README.md)

## LD01/LD02/LD08/LD12-E308 · Decode signed teacher coordinates from frozen features

Neither four-coordinate nor 32-dimensional features reach the registered reconstruction and prefix recovery gate. Mean pre-head teacher R² is **0.04504** for the learned bank and **0.01689** for widened dot. The exact signed-coordinate reference reduces late nMSE by **−0.47420 [−0.51567, −0.43452]**, while both learned pre-head effects have intervals spanning zero. Next localize the directly encoded cue products with an exhaustive balanced input census. [Role-separated probes and controls](../../scripts/replay_inputs/frozen_teacher_feature_recovery/README.md)

## LD00/LD10/LD13-E310 · Replicate exact composed training on RTX

The same two seeds and widths retain every checked optimizer bit on RTX PRO 6000. The composition saves **22.98–27.30%** versus the stable KAM comparator and **7.42–9.19%** versus indexing alone. Both within-KAM timing branches pass. Full wall time still exceeds widened dot by **30.4–39.7%**. [Paired hardware evidence](../../scripts/replay_inputs/expert_combined_optimizer_rtx/README.md)

## LD06/LD12-E313 · Qualify official arXiv version observables

The exact first official Atom HEAD returns **403**. The source stop leaves six registered routes untested and zero source body bytes. The prospective semantics distinguish documented submission or processing, metadata maintenance and announcement clocks. Historical title and abstract fidelity remain open. [Count-only source receipt and checks](../../scripts/replay_inputs/arxiv_version_source_scout/README.md)

## LD04/LD13-E314 · Score all original ROPES development questions

The frozen KAM and dot adapters get **54.78% / 46.54% EM** and **66.45 / 59.19 word F1**, with untouched at **34.95% EM / 49.22 F1**. KAM minus dot is **+8.23 [0.44, 16.43] EM points** and **+7.27 [0.30, 13.94] F1 points**, resampling 51 source components and three paired fits. The seven-component source-clean slice is descriptive. Both scorers agree itemwise and the separate grading job reproduces the aggregate exactly. Preserve the standard benchmark as scoped development evidence and seek independent inference transfer. [Official scores and source records](../../scripts/replay_inputs/ropes_standard_development/README.md)

## LD01/LD08/LD12-E071 · Prove the crossed control's information boundary

At fixed crossed products and one primitive sign, each true product is balanced. The product of the two true signs equals the product of the two crossed signs, so conditional variance can change across control assignments. The exact squared-risk identity guides interpretation of the matched supervised experiment. [Lean and rational replay](../../scripts/replay_inputs/crossed_cue_control_lean/README.md)

## LD02/LD04/LD05-E072 · Prove what an unmixed alias score can distinguish

Swapping separate alias metadata leaves the restricted first-layer query-to-record score table unchanged when the query and both local record rows stay fixed. The pair odds share that invariance even under a changed global denominator. A context-enriched key can distinguish the swapped assignments. Use this to target the second-layer supervision test while allowing other first-layer context reads. [Lean and rational replay](../../scripts/replay_inputs/first_attention_alias_rank_lean/README.md)

## LD00/LD10/LD13-E312 · Run exact variable loss masks in the full optimizer

All generated varying-mask and reference paths match the inspected numerical state. Including device descriptor work, the nominal 12.5% selected-row band saves **2.72–3.75% at width 48** and **0.58–2.04% at width 80**. The 25% band saves **1.76–2.49% / 0.04–0.15%**. The dense fallback passes. Zero sparse cells meet the 10% timing gate, and the planned further engineering is closed on this path. [Complete L4 timing and replay](../../scripts/replay_inputs/expert_variable_loss_mask/README.md)

## LD02/LD04/LD05-E315 · Supply the frozen decoder with true operand locations

The matched +6 attention-score bias raises strict four-view equality relative to the same-position-count sham by **+72.50 [41.94, 96.07] points** at width 48, positive across all five seeds. The independent native replay is exact for all 60 checkpoint-widths, and all 60 neutral shadow checks pass their declared bounds. Hard selection with both layers lowers strict accuracy relative to the softer bias. This generated development intervention supplies the labels as positions. The next matched training test uses addresses only during learning and changes the unordered alias pairs across roles. [Causal intervention, exact controls and scope](../../scripts/replay_inputs/contextual_operand_access/README.md)

## LD01/LD02/LD08/LD12-E316 · Measure which sign products the fitted features encode directly

Across all **104,976** input sign and scalar combinations per model, the adaptive KAM and dot mean pre-minus-post target cue shares are **−0.66** and **−0.14** points. Neither meets the prespecified head-loss gate. The strongest adaptive KAM seed places **97.43%** of cue energy on the designated modes post-head, almost all on their first product. The same imbalance already appears pre-head. Use separate supervision of both factors and a same-shape active objective control. Direct cue-product energy measures one basis in the fitted features. [Census and reconstruction](../../scripts/replay_inputs/frozen_cue_walsh_census/README.md) · [Exact mathematical scope](../../scripts/replay_inputs/cue_walsh_decomposition_lean/README.md)

## LD06/LD12-E317 · Gate a prospective Wikidata statement revision source

The official Census Gazetteer ZIP passes transport, ZIP, member, encoding and header checks, then fails the projected identity-row check. The **1,206,088-byte** response is discarded under the frozen rule, before any roster or Wikidata access. The failure does not identify an offending predicate. A separate generated-only parser can diagnose each predicate while retaining original membership gates. [Native Phase F stop](../../scripts/replay_inputs/wikidata_statement_revision_source/phase-f/PHASE_F_READOUT.md) · [Offline parser tests](../../scripts/replay_inputs/wikidata_statement_revision_source/offline-recovery/HANDOFF_E317_RECOVERY.md)

A separate sealed GET and independent offline parsers isolate **seven of 31,909** rows with documented alphanumeric area type codes. Six match the incorporated-place subset, and a consolidated-city sensitivity accounts for the seventh. The original numeric eligibility filter retains the identical ordered **18,271** national rows in either check. The diagnostic itself leaves roster release closed. [Verified predicate counts and source interpretation](../../scripts/replay_inputs/wikidata_statement_revision_source/phase-f-diagnostic/READOUT_PHASE_F_V3.md)

## LD04/LD12/LD13-E319 · Audit native WIQA matched perturbation capacity

There are **6,894** official development questions and **5,566** after the frozen whole-component exclusions. The mechanism rule retains three calibration and ten assessment graph pairs across two and five independent components. None is in-paragraph. The registered paired study stops before inference. The ordinary three-choice benchmark remains a distinct source role. [Exact source audit and sensitivity to path semantics](../../scripts/replay_inputs/wiqa_perturbation_source/README_E319.md)

## LD00/LD10/LD13-E318 · Replicate detached optimizer clocks and check CUDA graph observability

The exact detached optimizer comparison reproduces savings of **11.75–16.48%** versus stable KAM on L4 and **23.51–27.91%** on RTX PRO 6000. All four device-seed pairs pass exactness. Both profiling canaries link eight launch pairs and expose zero source node IDs and zero linked staging copies in the known two-grid fixture. RTX short-clock ratios also cross the 5% perturbation limit at width 48. Keep the clean clocks and close the original per-family attribution path. [Matched clocks and scope stop](../../scripts/replay_inputs/expert_cross_device_observability/README.md)

## LD01/LD04/LD12-E073 · Verify the crossed-control risk for arbitrary prefix predictors

Pair each possible current target with its negation while preserving the entire visible history, both crossed cue products, and the source weights. The cross term cancels for any fitted predictor based on those inputs. Conditional squared risk is the target's second moment plus squared prediction. The current-response witness breaks the pairing and lowers risk from 4 to 0. The result assumes the stated information restriction, while the trained compact encoder receives all four raw bits. [Lean proof and exact independent fixture](../../scripts/replay_inputs/prefix_crossed_fiber_risk_lean/README.md)

## LD04/LD12/LD13-E325 · Qualify an independently authored qualitative reasoning benchmark

The pinned QuaRTz training-file resolver passes its revision check and redirects to a CDN address outside the first registered host restriction. An independent metadata-only check validates the vendor CDN and expected Xet path shape without following it. The real generated parser verifies role-limited projections at the official **2,696 / 384** shape. Ordinary development scoring and a source-exclusive causal panel require distinct admissions. No native body or model outcome enters these receipts. [Metadata stops and decoder qualification](../../scripts/replay_inputs/quartz_evidence_source/README.md)

## LD06/LD12-E329 · Confirm the original numeric Census roster with two exact reads

The corrected source gate validates the same ordered numeric place rows from two byte-identical 1,206,088-byte ZIPs. Independent projection and ranking freeze **16 development / 16 confirmation** addresses, with ten independent components each, after excluding 380 cross-stripe shared-name components. This confirms the geography-only frame. No historical entity or population field is opened. [Roster counts, private commitments and replay](../../scripts/replay_inputs/census_confirmed_geography/README.md)

## LD02/LD05/LD12-E074 · Bound the headwise motion needed to reverse a matched alias ranking

Lean verifies two endpoint bounds and one symmetric midpoint bound for a fixed candidate pair. The change splits exactly into signed query and differential-key terms. On a sharp planar witness the required raw margin change is **4**, the midpoint bound is **4**, and both endpoint bounds give **4√2**. Use the decomposition to quantify how learned second-layer scores change. Its scope is one head and two candidate logits. [Checked statement and fixtures](../../scripts/replay_inputs/alias_margin_displacement_lean/README.md)

## LD06/LD12-E327 · Freeze a retained electronic amendment source prospect

The authority distinguishes electronic receipt day, the reported fiscal period and the archive capture. The frozen Q2 2020 and 2022 roles require independently reconciled complete amendment families with stable and changed exact-cent payloads. No dataset response is requested during this prospect. The available ordinary API credential is still needed for the named source gates. [Protocol and tracked-exposure audit](../../scripts/replay_inputs/fec_amendment_source_prospect/README.md)

## LD01/LD02/LD08/LD12-E320 · Give a causal prefix learner both teacher coordinates

All 30 fixed-exposure L4 fits completed. Explicit factor supervision reaches the joint development release threshold in **one of five** paired seeds, short of four. Individually, the bank passes in 3/5 seeds and widened dot in 2/5. Their mean late development nMSE improvements over scalar-only are 0.3474 and 0.2380. The comparison against the crossed auxiliary control is 0.2517 and 0.0580 on the same scale. Both new held roles and the earlier E290 held roles remain closed. Examine the two coordinate blocks separately and distinguish direct coordinate error from recoverable signal and the late prior-only gain. [Protocol, physical jobs, gate replay and aggregates](../../scripts/replay_inputs/factor_supervision_development/README.md)

## LD06/LD12-E331 · Map the frozen roster to current exact Wikidata identities

All **16 development and 16 confirmation** Census places resolve uniquely with exact P774 and preserve all six complete cross-state town-name components per role. Four serial requests delivered 6,794 bytes and zero historical or population evidence. Zero mapped items conflict with prior reservations or with another selected code. A new stage must separately resolve item revision metadata at the planned historical cutoffs before any statement retrieval. [Identity scope and aggregate](../../scripts/replay_inputs/census_wikidata_identity/README.md)

## LD04/LD12/LD13-E330/E335/E338 · Verify ordinary QuaRTz development source custody

The previous zero-body checks were preserved. A documented exact CDN path used CloudFront-style names with additional publisher fields. After a separate scoped metadata and body review, the exact pinned publisher train and development SHA-256 values match **415,195** and **54,296** bytes. Two independent label-blind audits agree on 2,696 train ancestry rows and 384 eligible ordinary development rows. Exact parent grouping has **41** groups, maximum ten, with no training parent crossings. The exact-clean and release-flip claims remain withheld and the official test split stays unopened. [Transport, Parquet and concordant source decisions](../../scripts/replay_inputs/quartz_verified_source/README.md)

## LD01/LD02/LD08/LD12-E075 · Bound direct representation error from its matching factor

For finite cue worlds, the teacher alignment depends exactly on the matching Walsh coefficient. The squared error splits into the nonmatching residual energy and the error of that coefficient relative to the teacher. The sharp normalized lower bound gives the exact zero-match case. A full channel safely bounds the contribution of its coordinate block under the stated energy condition. A nonlinear decoder can still recover products from separately visible signs. Lean checks **18** statements and an independent rational fixture covers **2,484** cases. [Proof, axiom audit and fixture](../../scripts/replay_inputs/normalized_walsh_factor_bound_lean/README.md)

## LD04/LD13-E324/E333 · Test whether visible ROPES fields drive the paired gain

All seven readers reproduce all 11,816 archived full-context outputs before the new grade. The registered **word-F1** interaction is **+0.50 [−8.75, +7.38] points** across 1,688 development questions and 51 source components, with two of three positive seed pairs. It misses the primary gate. Situation visibility has a positive secondary interaction of **+7.90 [2.06, 13.90]** F1 points, with all three seeds positive. Five original jobs contribute complete results and two timing-only stops are recovered by four separate RTX phases. The second grader run is byte-identical. [Full scorecard, controlled visibility scope and replay](../../scripts/replay_inputs/ropes_context_visibility/README.md)

## LD01/LD02/LD08/LD12-E337 · Measure which factor can be recovered within one fit

All **120** checkpoint development endpoints replay exactly. Independent calibration and assessment groups preserve the original held closure. Positive diagonal calibration reaches the practical gain threshold for three of four architecture/block comparisons. Additional signed or joint affine calibration and the raw four-dimensional feature do little. Zero seeds in either architecture recover both factors at 0.25 R² in the same fit. The weakest block averages 0.048 for the K4 bank and approximately zero for widened dot. The next causal step holds the auxiliary gradient norm fixed while changing its allocation across factors. [Aggregate decisions, exact readback and control scopes](../../scripts/replay_inputs/factor_training_diagnostics/README.md)

## LD00/LD10/LD13-E323/E341 · Diagnose the two failed external graph probes

The first generated L4 canary stops on the Systems version after the installed Nsight Compute module leaves CUDA's Systems executable on the path. A separately pinned job verifies the actual Systems 2024.6.2 binary, compiles the generated probe and reaches node tracing. At that point the client graph-ID query returns CUPTI error 39, which is the CUDA 12.8 multiple-subscriber restriction. No training trace is admitted. A direct single-subscriber Activity API probe is a separate follow-up. [NVIDIA CUDA 12.8 CUPTI result codes](https://docs.nvidia.com/cupti/12.8/api/group__CUPTI__RESULT__API.html)

## LD01/LD07/LD10/LD12 · Verify convergence and slow growth in a product learner

For one scalar coefficient and ordinary gradient descent, an aligned nonzero pair reaches the positive target, with the update gap and rate verified in Lean. Both a zero start and an exactly opposed trajectory can avoid learning the target. The early-growth cap gives at least 112 updates in the exact tiny-initialization fixture before the factor can reach one half. This is a controlled optimization model. The tested AdamW architecture has separate measured dynamics. [Seventeen checked statements and 2,531 rational controls](../../scripts/replay_inputs/factor_product_convergence_lean/README.md)

## LD04/LD12/LD13-E334 · Score an independently authored native reasoning benchmark

All **384** official QuaRTz development questions receive the publisher's rule and original choices. The original-order KAM–dot accuracy effect is **+4.17 [1.29, 7.12] points**, positive in all three pairs. Untouched Llama scores 82.03%, above both adapters. Pooling both orders shifts KAM–dot to −0.61 points. KAM gets both orders independently right 15.19 points more often than dot. The rule improves each reader's original-order accuracy. The official test and the exact-clean claim remain separate. Seven HPG GPU outputs pass their admission gates and both native scorer replays are bit-identical. [Scores, source scope and uncertainty](../../scripts/replay_inputs/quartz_matched_development/README.md)

## LD02/LD04/LD05/LD12-E322 · Train native contextual evidence addresses

All **60** L4 fit cells complete. Zero architecture-by-seed fits meet all width-48 competence gates. Both auxiliary terms raise mean true-slot mass substantially, with **16.25–16.26%** under true targeting and **15.72–15.74%** under matched sham, compared with **6.98–8.02%** answer-only. True-supervised strict equality reaches at most **1.20%** among the four width-48 means. Preserve both new held widths and the original E301 closure. A read-only follow-up tests signed query and differential-key motion on the same sealed development checkpoints. [Fixed-exposure metrics and exact gate computation](../../scripts/replay_inputs/contextual_address_supervision/README.md)

## LD04/LD12/LD13-E345 · Account for the QuaRTz answer-order effect

On the same E334 development outputs, KAM loses **15.80 [12.22, 19.56] points fewer** between pooled and both-layout correctness. Combined with the pooled KAM-minus-dot difference of −0.61 points, this gives **+15.19 [11.72, 18.88]** for both orders independently. The prespecified native lead is an aggregate of opposite official-letter class effects. The exploratory replay preserves the exact original tie rule and all 384 rows. [Decomposition and checked group intervals](../../scripts/replay_inputs/quartz_choice_order_diagnostic/README.md)

## LD07/LD10 · What norm-matched allocation can guarantee

For two normalized factor gradients with cosine ρ, the best achievable smaller alignment at auxiliary norm R is R√((1+ρ)/2). Balanced effective contributions attain that bound when the gradients are not opposed. The frozen E340 policy accepts an exact case where weight clipping preserves the gradient norm and leaves one factor with negative alignment. The scalar objective and AdamW can further change the update direction. The paired replay will measure all three directions at the same optimizer steps. [Lean proof, exact fixtures and policy replay](../../scripts/replay_inputs/norm_matched_factor_descent_lean/README.md)

## LD06/LD12-E344/E347/E348 · Qualify a public minutely revision archive

All four prospective 16-state OpenStreetMap windows qualify on the documented foundation archive. Two parsers agree on all 65 state responses, and all 64 registered diffs report a valid size under the frozen caps. The first endpoint stopped at a redirect. A separate header receipt verifies the published destination and the direct archive returns 129 HTTP 200 responses. The archive metadata supports a bounded count of adjacent changed and stable revisions as the next source study. Pair availability and historical first-public time remain open. [Original stop, verified redirect and direct metadata receipts](../../scripts/replay_inputs/osm_replication_source/README.md)

## LD04/LD05/LD13-E346 · Transfer native continuation and order tests to PIQA

The seven matched frozen readers cover all 1,838 author validation questions at the referenced character-normalized metric. KAM leads dot by **+0.15 [−0.69, +0.96] points**. The matched goal-visibility interaction is **−0.51 [−1.66, +0.65] points**. A separate explicit A/B prompt gives **+22.76 [20.90, 24.67]** points for KAM versus dot when each order has to be correct, with **+0.05 [−0.64, +0.75]** after pooling the two margins. Both results replicate the separation of pooled quality and order consistency on QuaRTz. The untouched reader is slightly ahead of KAM in the strict-order comparison. [Standard scores, paired controls, and HPG provenance](../../scripts/replay_inputs/piqa_matched_development/README.md)

## LD06/LD12-E351 · Count natural changed and stable map revisions

The full capture verifies 64 archived diffs and 170,494 node-version rows. The narrow amenity locator admits 40 candidate nodes in five dependence families. None yields an eligible family edge under the fixed changed-versus-stable matching rules, so the exact maximum is zero. The four short windows support a source-capacity conclusion and no model benchmark. [Independent parsers, counts and exact matching replay](../../scripts/replay_inputs/osm_revision_source_capacity/README.md)

## LD04/LD05/LD13-E352 · Transfer a fixed correction for answer order

A median displayed-letter offset fitted without labels on QuaRTz raises dot’s PIQA both-order accuracy from **37.58% to 61.32%**. The correction reduces the KAM–dot gap from **22.76 points to 0.82 [−0.47, 2.13]** and passes both prespecified forward gates. Dot’s corrected fair one-order accuracy is 77.71% and its unchanged two-order pool is 84.58%. The maximum rate attainable by any one constant on these fixed outputs is 61.75% for independently correct orders. Lean verifies the exact half-open feasibility interval and finite maximum. [Transfer and exact replay](../../scripts/replay_inputs/letter_offset_transfer/README.md) · [Nineteen Lean statements](../../scripts/replay_inputs/letter_offset_intervals_lean/README.md)

## LD04/LD05/LD13-E350 · Evaluate social commonsense with the same readers

On all 1,954 Social IQa validation questions, raw continuation accuracy is **48.62% untouched, 48.60% KAM and 47.73% dot**. The KAM–dot gap is **+0.87 [−0.03, +1.79] points** and excludes the registered +2-point gain at the paired upper bound. All three gain about 11.77 points when the publisher context is present. Across six aligned A/B/C orders, KAM leads dot by **1.21 [0.41, 2.01]** pooled points. The untouched point estimate is higher. Compare balanced three-order pools against the exact six-order reference before changing inference work. [Source, complete metrics and GPU receipts](../../scripts/replay_inputs/social_iqa_matched_development/README.md)

## LD04/LD05-E332 · Locate the second-block alias response

Width 48 passes the narrow score localization gate, with 8.32% strict two-slot reversals under true-address supervision and 1.04%/0.63% under answer-only and trained sham. Of successful true-trained cases, 5,055/5,114 pass at both fixed queries when only the candidate-key difference changes. Query-only passes three. Shuffled target reverses at a similar rate, and a complete strict answer effect remains absent. Test whether swapping only those key rows mediates actual answers before fitting another routing objective. [Frozen readout and full controls](../../scripts/replay_inputs/contextual_alias_margin/README.md)

## LD01/LD07/LD10-E340 · Balance two supervised factor gradients at fixed norm

Both architectures miss the +0.10 weaker-factor gain and recover both factors in 0/5 balanced seeds. Active balanced steps range from 95.70% to 99.22% across all ten fits. Late causal nMSE does improve from 0.652 to 0.632 for the bank and 0.707 to 0.675 for widened dot. The exact optimizer replay measures the sign with which each factor aligns to the observed AdamW update. The next fit changes the cross-factor derivative through normalization while preserving the forward feature and auxiliary gradient norm. [Thirty-fit result and verification](../../scripts/replay_inputs/factor_gradient_redistribution/README.md)

## LD04/LD05/LD13-E354 · Test balanced three-order scoring

Exact additive letter scores require only three balanced layouts. On all 1,954 Social IQa validation questions, the two balanced triples preserve **95.09–96.57%** of six-order decisions across the seven readers. **Zero of fourteen** checkpoint and layout cells clear both thresholds. The exact parity residual explains when either triple can change a six-view winner. A future early stop needs a bound or independently calibrated estimate of the unseen layouts. [Fixed-output study](../../scripts/replay_inputs/social_iqa_cyclic_quality/README.md) · [Seventeen verified statements](../../scripts/replay_inputs/cyclic_choice_pooling_lean/README.md)

## LD00/LD10/LD13-E355 · Restrict the output head to displayed letters

Both restricted BF16 matrices are substantially faster on the generated L4 and RTX PRO 6000 fixtures. Both change candidate logits and fail the bit-exact qualification on both devices, even though the generated canonical winners and top tie sets all agree. The native readers keep the stock head. Preserve the implementation as a diagnostic for numerical paths and device-specific exact projection. [Exact generated comparisons](../../scripts/replay_inputs/restricted_choice_projection/README.md)

## LD07/LD08/LD09/LD10-E349 · Compare gradients with the actual AdamW step

All 30 exact E340 trajectories replay. In the balanced arm the auxiliary direction is locally downhill for both factors at **40/40** sampled ages per architecture. After including the scalar task gradient the count drops to **28/40** for the bank and **29/40** for widened dot. The actual stored AdamW displacement points downhill for both at **9/40** versus **5/40** under native supervision for each architecture. These are same-batch directional signs at repeated fit ages. [Complete direction and optimizer-state audit](../../scripts/replay_inputs/optimizer_factor_direction/README.md)

## LD01/LD07/LD10-E356/E360 · Bound the gradient edit before rescaling

The full-strength cross-block derivative edit stops at the generated eligibility gate, with **1–4/48** qualifying updates across six lanes. Scale cancellation accounts for all 273 fallback decisions. A distinct bounded rule caps the edit norm at one half the stock auxiliary norm, giving exact radial scale bounds **[2/3, 2]**. On a new generated L4 tape all six lanes qualify on **48/48** updates. Longer matched fits are a separate decision. [Full-strength stop](../../scripts/replay_inputs/cross_block_normalization_test/README.md) · [Fresh bounded check](../../scripts/replay_inputs/bounded_cross_gradient_canary/README.md)

## LD00/LD10/LD13-E342/E358 · Attribute generated GPU activity without an external profiler

Direct CUPTI compilation and exact generated endpoints pass. The strict source-graph verifier stops on HiPerGator because the trace reports executable graph identity. A separate diagnostic with the original traces sealed in place authenticates all 16 executable IDs and their launch links. Original source-node attribution and exact external staging-copy links still fail the registered checks. [GPU receipts and in-place replay](../../scripts/replay_inputs/direct_cupti_graph_identity/README.md)

## LD04/LD05/LD12-E357 · Swap the requested candidate keys in the frozen reader

Across 20 frozen true-address readers on fresh generated contexts, the requested minus nonrequested key transplant gain in two-direction candidate ranking is **+0.04 [−0.45, +0.43] points**. The all-row strict first-alias effect is zero. Correct stock reversal also fails its inversion and seed tests. The earlier observational score variation does not establish a route that controls these answers. [Causal operand grid and uncertainty](../../scripts/replay_inputs/contextual_alias_key_intervention/README.md)

## LD04/LD05/LD13-E359 · Certify when unseen answer layouts cannot change a winner

Weighted per-candidate error budgets compose across unseen score layouts. With independently realizable errors, a simultaneous adverse completion attains the pairwise lower gaps. Against earlier rivals the lower gap must be strictly positive under the original tie rule. Against later rivals it may be zero. Unseen margins from the other balanced triple contribute half their bound to the six-order center. Empirical calibration requires independent components and separate runtime tests. [Proof and exact fixture](../../scripts/replay_inputs/parity_stopping_certificate_lean/README.md)

## LD00/LD10-E365/E366 · Correlate staging copies with explicit driver calls

The original generated Runtime path reports 16 physical copies and zero links under the exact staging contract. In the new L4 canary, explicit Driver copies recover **16/16** callback, API and device joins and pass the scoped staging order. Original source-node identity remains unresolved in both lanes. [Generated physical comparison](../../scripts/replay_inputs/cupti_direct_copy_links/README.md)

## LD06/LD12-E353/E362/E367–E369 · Verify retained annual regulation editions

The original eCFR documentation returns a redirect before any native reads. The separate annual GovInfo roster verifies **four exact 2021–2022 volume bodies** and commits **19,286,004 bytes**. Bounded range headers establish precise lengths after the initial HEAD omits the length field. [Annual source evidence](../../scripts/replay_inputs/annual_cfr_source/README.md) · [Original eCFR scope](../../scripts/replay_inputs/ecfr_temporal_source/README.md)

## LD06/LD12-E370 · Measure exact numeric-change capacity in annual CFR editions

Two independent parsers agree on the four 2021–2022 commissioning volumes. Title 13 supplies **3 matched change/control pairs** and Title 16 supplies **0**, below the floor of **6 overall and 2 per title**. The two matched unit classes satisfy the class criterion. Replication volumes stay closed. [Count-only census and replay](../../scripts/replay_inputs/annual_cfr_source/census-e370/README.md)

## LD06/LD12-E375 · Register a retained npm release declaration prospect

The full npm metadata format documents per-version publication times and Node engine declarations. The prospect freezes exact before/at-publication cutoffs, stable and quiet controls, and independent eight-project rosters. Generated tests exercise the cutoff and parser rules. Source capacity remains unmeasured. [Documentation-only prospect and generated fixture](../../scripts/replay_inputs/npm_retained_release_metadata/README.md)

## LD04/LD05/LD13-E361 · Score the entire author DREAM development split

The seven frozen Llama readers score 2,040 native questions. The three paired KAM checkpoints gain **+0.90 [0.24, 1.57] points** over dot in author option order. This excludes the 2-point useful gain. The printed dialogue improves every frozen reader by approximately 40 points. This release covers the full dialogue intervention and standard choice accuracy. [Author-development scores and custody](../../scripts/replay_inputs/dream_matched_development/README.md)

## LD01/LD07/LD10-E363/E374 · Trace the harm of suppressing cross-block gradients

Thirty original-tape fits show that the bounded cross-gradient decrease raises mean late nMSE by **0.349 in K4 and 0.333 in widened dot** and nearly eliminates first-factor affine recovery in both. An independent generated replay separates tangent and radial edits at exact cloned AdamW states. Lean establishes the local geometric effects and exact counterexamples where shared-encoder or Adam updates change the decomposition. [Matched fits](../../scripts/replay_inputs/bounded_cross_gradient_training/README.md) · [Physical motion](../../scripts/replay_inputs/normalization_radial_tangent_readback/README.md) · [Lean audit](../../scripts/replay_inputs/normalization_radial_tangent_lean/README.md)

## LD04/LD05/LD12-E364 · Deliver the native value from the correct alias address

With the learned reader frozen, an externally supplied true address takes strict complete first-alias recovery from **0% to 99.00%** on the 384 fresh generated contexts. Externally supplying an unrequested address scores zero. The same-position opposite-bit donor moves the native answer reliably relative to the earlier sham. This separates correct-address delivery from downstream use in the studied grammar. [Causal native value comparison](../../scripts/replay_inputs/contextual_alias_value_oracle/README.md)

## LD00/LD10/LD13-E372 · Check typed explicit graph template lineage

Both source and deliberate clone edges map exactly on the host. The previous **16/16** explicit Driver copy joins reproduce. Zero of 16 captured device kernel activities match either typed template node set. Exact original-source attribution stops under the installed L4 CUPTI ABI. [Typed mappings and scoped stop](../../scripts/replay_inputs/cupti_explicit_template_identity/README.md)

## LD00/LD10/LD13-E373 · Isolate mixed-precision reduction in restricted choice scoring

The same setting change leaves all tested full-output logits exact and removes over **99.6%** of restricted-projection mismatches on both L4 and RTX PRO 6000. **5/6,318** remain per restricted path and device. All generated decisions agree in both orders with the changed setting. Exact replacement remains closed. [Independent device audit](../../scripts/replay_inputs/choice_projection_reduction/E373_EVIDENCE.md)

## LD04/LD05/LD13-E371 · Evaluate adaptive layout stopping on grouped DREAM

The three disjoint primary roles fix the slope, margin budget and actions in order. The held replay saves **43.12%** of logical presentations, with **3/7,777** reader decisions that differ from full pooling and a **0.8954%** one-sided upper component mismatch bound. Bare-stem grouping identifies **69** cross-role components and limits the independence claim. The replay passes its frozen gates. Physical time and real-batch parity require a separate checked run. [Full decision and sensitivity](../../scripts/replay_inputs/dream_parity_stopping_replay/README.md)

## LD04/LD05-E379 · Prove the optimum for whole counterfactual families

For a fixed observation, a deterministic decoder must choose one address. Several families can all succeed exactly when each is internally consistent and every shared observation across families requests the same address. The largest compatible set therefore gives the exact complete-family count. The Lean counterexample reaches **99.901%** row accuracy and at most **1%** complete-family accuracy. [Proof, examples and exhaustive fixture](../../scripts/replay_inputs/complete_address_observability_lean/README.md)

## LD06/LD12-E378/E381 · Verify RubyGems publication-cutoff capacity

The initial transport stops on digest syntax. The separate format repair verifies **all eight responses, 446,165 bytes and 1,356 plain retained versions** with two parsers. The frozen matching rule yields **4 pairs** across three projects and both strata, below the minimum of **6**. Later source roles stayed closed. [Count-only commissioning and generated replay](../../scripts/replay_inputs/rubygems_temporal_commissioning/README.md)

## LD04/LD05/LD13-E380 · Test passage-specific gains on BoolQ

The full-context KAM–dot accuracy gap is **−0.22 [−0.62, +0.17] points** on all 3,270 author development questions. The paired interaction for adding the passage above its title is **−0.88 [−1.62, −0.12] points**. Both gates miss across three frozen seed pairs. The experiment separates a conventional native score from the amount each reader gains when the passage becomes visible. [Complete benchmark and source custody](../../scripts/replay_inputs/boolq_matched_development/README.md)

## LD00/LD10/LD13-E382 · Compare surviving stock shape differences with exact real dots

Both GPUs reproduce the original E373 counts. Among five stock–restriction differences per restricted-Off lane, the exact BF16 target agrees with the restriction at **three** and full stock at **two**. All five are in the ambiguous part of the conditional FP32 bracket. Exact real dot rounding and the observed native PyTorch output are separate fidelity goals. [Integer oracle and two physical receipts](../../scripts/replay_inputs/choice_projection_exact_real/README.md)

## LD01/LD07/LD10-E376 · Separate radial, tangent and scale policies over training

The full decrease reproduces the harm in all ten paired architecture and seed trajectories, raising late nMSE by **0.362** for K4 and **0.328** for widened dot. Adding the radial component clears both prespecified harm comparisons in both architectures. The tangent-only effect misses the equivalence requirement and changes direction after adding the radial component. Scale alone also harms learning. Neither exclusive component explains the trajectory effect under the registered decision. [Full fifty-run factorial and bootstrap](../../scripts/replay_inputs/radial_tangent_gradient_training/README.md)

## LD06/LD12-E383 · Count independent PyPI requirement changes

Nine of ten fixed Simple Index metadata bodies qualify, supplying **3,431,203 bytes** and **980** exact retained releases. The census finds **13** matched change/control pairs across eight source components, both strata and three years. It passes the provisional six-pair gate. Exact prefix confirmation precedes the separate source replication. [Source scope, aggregate and generated replay](../../scripts/replay_inputs/pypi_retained_python_requirement/README.md)

## LD07/LD10-E385/E386 · Derive the closest constrained AdamW step and audit regime coverage

Lean 4.23 verifies 25 statements covering the two-constraint projection, unique closest displacement, opposition and the conditional finite-step descent result. A separate exact rational replay checks 8,400 proposals and 33,600 feasible competitors. On HPG, both 40-state generated AdamW samples missed the registered absolute gradient-cosine range at every state. Exact stock optimizer replay passed in all 80 cases. The projected-update success decision remains closed at the geometry gate and has no fresh factor-loss estimate. [Lean replay](../../scripts/replay_inputs/post_adam_two_constraint_lean/README.md) · [Physical receipts and reducer](../../scripts/replay_inputs/cloned_post_adam_constraints/README.md)

## LD06/LD12-E387/E388 · Confirm two independent temporal source cohorts

The original PyPI cutoff census reproduced in all nine admitted projects. The independent prime cohort used disjoint projects and anchor years, with 13 matched changed/stable pairs across seven projects, two topical strata and 2023–25. Its cutoff prefixes and complete capacity census also reproduced in all nine admitted projects. Each first pass left one capped response outside the census. Source feasibility is established for the registered retained-upload clock, so a frozen owner-local evaluation can now measure temporal retrieval. [Methods and evidence](../../scripts/replay_inputs/pypi_retained_python_requirement/README.md)

## LD04/LD05-E377 · Test the frozen readout on new pair combinations

The complete learned address and learned native-value read gates miss on the sealed generated split. The frozen bilinear probe, stock rank, query-only and mismatch each solve zero of 5,760 complete contexts. Delivering the correct address to the existing value read gives 5,697/5,760 (98.91%), versus zero for the sham. The second-block exact-collision ceiling stays much higher than the measured row accuracy. [Final methods and counts](../../scripts/replay_inputs/frozen_alias_address/README.md)

## LD07/LD10-E391/E392/E393 · Localize the gradient opposition

Both models reproduce near-antiparallel encoder factor gradients despite moderate raw cosines in 35/40 independent states. Removing the observed radial component releases zero. Lean verifies a restricted-span norm condition sufficient for separation and exact counterexamples without it. A new two-tape, five-seed probe finds the effect already at initialization with >93% mean output-head factor energy, then finds only three opposed seeds of five per tape and architecture at age 96. [Signed gradient results](../../scripts/replay_inputs/factor_gradient_alignment/README.md) · [Spectrum and age](../../scripts/replay_inputs/encoder_pullback_spectrum/README.md) · [Lean](../../scripts/replay_inputs/pullback_angle_lean/README.md)

## LD06/LD12-E390 · Match temporal routes on confirmed PyPI cohorts

At an equal eight-card budget, typed upload time and calendar recency tie at 52/52 native final endpoints. BM25 recovers 40/52, with a +23.21 point project-equal typed–BM25 difference. Missing-clock controls expose a separate expected benefit of explicit time typing. [Held temporal routing](../../scripts/replay_inputs/pypi_typed_temporal/README.md)

## LD00/LD13-E384 · Time adaptive DREAM scoring on the actual GPU

The RTX staged path saves 40.14% in paired median ready-window wall time and misses exact archived and same-window numeric fidelity. The baseline grouping itself changes archived logits on 333 of 85,680 triplets while preserving all full pooled winners. [Timing and reproduction](../../scripts/replay_inputs/dream_staged_serving/README.md)

## LD04/LD12/LD13-E389 · Compare temporal dialogue on the native author metric

Across all 1,104 original TimeDial challenge items, KAM achieves 69.44% exact top-two recovery, compared with 65.01% for dot and 69.66% for untouched Llama. The paired KAM–dot difference is +4.44 [2.97, 5.95] points with three favorable seeds and clears the practical gate. The visibility interaction is −0.88 [−2.88, +1.09] points and misses. [Matched metric and plot](../../scripts/replay_inputs/timedial_matched/README.md)

## LD06/LD12-E396 · Check capacity for a same-day timestamp benchmark

Excluding the E390 matched event neighborhoods leaves zero same-day changes and 15/11 stable commissioning/replication transitions. Native day occupancy peaks at three/six cards, below eight, and the fixed replication gate stops. [Capacity and generated control](../../scripts/replay_inputs/pypi_same_day_capacity/README.md)

## LD07/LD10-E397 · Test output-head centering at matched gradient size

The shared mean-head component explains the severe pair opposition in this generated panel. Centered factor heads average cosine around −0.05, versus −0.994 for the native heads. Matching the native auxiliary gradient norm is out of range in 38/40 states per architecture, so the one-step method does not clear its eligibility gate. [Exact clone and head decomposition](../../scripts/replay_inputs/output_head_centering/README.md)

## LD00/LD10/LD13-E395 · Isolate companion-dependent DREAM score drift

The original batch assignments reproduce all 24,480 archived triplets for two frozen RTX readers. Changing companion prompts reproduces all 96 archive-to-window mismatches at either target slot. Swapping only the target slot leaves 98 difference cases and 32 controls exact. The first observed target state changes appear in layers one and two. No accelerated exact path follows from this isolation. [Physical replay and receipts](../../scripts/replay_inputs/dream_batch_fidelity/README.md)

## LD07/LD10-E400 · Test centered head coordinates at matched affine capacity

All three head parameterizations have identical raw logits at initialization. Mean centering improves K4 factor-one loss by 0.05042 [0.02465, 0.08233] versus the zero offset and worsens factor-two loss by 0.05271 [0.02400, 0.08142]. Neither architecture improves both factors against the equal-capacity controls. [Fixed training and paired metrics](../../scripts/replay_inputs/affine_head_centering/README.md)

## LD12/LD13-E399 · Qualify TORQUE event-set identities before scoring

The exact author development file has 1,483 questions. The independently generated position lattice leaves 15 accepted event spans unrepresented, so native scoring remains closed under the registered full-denominator rule. The author-processed F1/EM is separate from the raw spans. [Source scope and generated decoder](../../scripts/replay_inputs/torque_set_admission/README.md)

## LD00/LD10-E401 · Test companion lengths at fixed prompt content and placement

Generated companion rows with the recorded original and regrouped lengths reproduce all 50 selected changes in the first frozen RTX reader. The earliest final-query changes start at the attention context before output projection, 47 in layer one and three in layer two. [Separate geometry and content controls](../../scripts/replay_inputs/dream_peer_mask_geometry/README.md)

## LD00/LD13-E399 · Qualify the cached index-set decoder independently

The pinned constrained set grammar agrees with the uncached generated reference on both adapted readers across all four width buckets. Its forced 65-forward B8 clock is 1.02–1.48 seconds on RTX. The TORQUE native source gate stays closed. [Canary clocks and eligibility](../../scripts/replay_inputs/torque_set_admission/README.md)

## LD07/LD10-E404 · Trace hidden mean drift after fixed centering

The fixed initial center loses its separation as the head inputs move. Across 19 opposed states in each new matched cohort, estimating the current center on an independent minibatch releases 17 per architecture. An orthogonal shift of the same length releases zero. The earlier five-seed trajectories reproduce the signature. [Fixed-state mean-shift assay](../../scripts/replay_inputs/head_center_drift/README.md)

## LD00/LD10-E407 · Prove the padded batch capacity used by the geometry repair

For F full-width active rows and S short active rows, the least masked B8 work is max(ceil((F+S)/8),ceil(F/7)). Lean checks the constructive row and dummy assignment, and separate exact replay verifies 2,025 minimal counts and 17,153 schedules. [Verified batch bound](../../scripts/replay_inputs/masked_b8_packing_lean/README.md)

## LD00/LD10/LD13-E405/E406 · Preserve DREAM numerical families and inspect the contributing GPU dispatch

The two registered mask-preserving scouts replay every archived score and staged action exactly. Paired ready-window savings after charging mask planning are 40.88% (untouched) and 39.62% (dot). A separate paired device factorial confirms implicit Flash and explicit masked efficient or math dispatch on generated tensors. [Exact timed scout](../../scripts/replay_inputs/dream_mask_family_serving/README.md) · [Two-device generated dispatch](../../scripts/replay_inputs/sdpa_mask_gqa_factorial/README.md)

## LD07/LD10-E409 · Audit the moments required by moving affine head coordinates

Lean verifies that a fixed shift of an affine center transports the first, squared and mixed gradient moments, including composition and compatibility with EMA updates. Diagonal moments alone are insufficient: histories with the same means and diagonal squared moments can produce shifted seconds of zero and four. [Proof and 1,348 exact replays](../../scripts/replay_inputs/affine_moment_transport_lean/README.md)

## LD02/LD04/LD06-E394 · Verify the alias basis and key-only control assumptions

Lean verifies seven statements for the finite-real cross moment and the identical-input limit. Under a nonzero scalar-identity canonical signed cross moment, orthogonal basis maps allow recovery of the canonical cross dot products. Two dictionaries with identical key-only observations and distinct target keys permit at most one correct deterministic prediction. The generated exact fixture checks all 180 distinct-target and prediction combinations. The proofs specify the premises and were checked independently of the frozen reader assessment. [Exact proofs and fixture](../../scripts/replay_inputs/alias_metric_basis_lean/README.md)

## LD07/LD10-E410 · Construct an invariant baseline for affine head optimization

Coordinate moment transport alone leaves an optimizer that uses a diagonal in a different coordinate system. The exact matched control conjugates the effective diagonal preconditioner with the affine coordinate map. It applies a structured slope–intercept correction in linear work, and its decoded effective step equals the original for arbitrary head width. Dropping those terms can change the intercept even with zero effective intercept gradient. Nine Lean statements and 645 independent exact dense-matrix cases close the algebraic gate. A rounded runtime match and any learning effect are separate decisions. [Proof, control and exact fixture](../../scripts/replay_inputs/affine_preconditioner_congruence_lean/README.md)

## LD07/LD10-E411 · Separate the affine head's decay effect

Under E408's anchored bias coordinate, the shared nominal AdamW decay induces a center-dependent effective intercept forcing of 0.00003 times the current projection through the initial head. This is separate from the learned diagonal update and transport of mixed moments. Lean proves the pushback and the exact compensation. The isolated 240-step recurrence has a sharp coefficient 0.0071742493 multiplying the largest absolute projection on its path. That bound covers decay alone. A new matched training test should hold effective decay and rounding fixed before attributing an effect to preconditioning. [Six checked identities and exact replay](../../scripts/replay_inputs/affine_head_decay_lean/README.md)

## LD04/LD05/LD13-E402 · Freeze four balanced answer orders for TimeDial

The exact two-layout bridge passes for all seven readers. On the same panel, four-layout pooled KAM–dot accuracy is +0.75 [−0.06, +1.59] points, missing the registered +2 threshold. The relative benefit of full dialogue over options alone is +0.09 [−1.35, +1.56] points. Strict correctness in every order favors KAM over adapted dot and leaves untouched Llama first. [Results and original bridge](../../scripts/replay_inputs/timedial_balanced_layouts/README.md)

## LD04/LD05/LD12/LD13-E403 · Evaluate all author QuAIL development questions

Native accuracy is 73.66% untouched, 73.77% KAM and 73.81% dot. KAM–dot is −0.05 [−0.71, +0.64] points. Relative passage benefit is −1.17 [−2.27, −0.08] points. Neither author temporal category shows an established native accuracy lead. The exact key opened after the seven-reader seal and a source-schema repair leaves the denominator, original indices and scoring intact. [Benchmark, type census and paired checks](../../scripts/replay_inputs/quail_matched_development/README.md)

## LD00/LD10/LD13-E405 · Complete the seven-reader DREAM repair

Every RTX checkpoint meets combined archived fidelity and clock gates. The full and staged arms match 85,680 and 48,780 archived score triplets, and all 14,280 staged actions match. Paired ready-window reduction is 40.14% at the median across readers, with a range of 38.81–40.88%. The existing stopping policy makes three archived decisions that differ from full pooling. [Exact full-panel physical replay](../../scripts/replay_inputs/dream_mask_family_serving/README.md)

## LD07/LD10-E408 · Train with a moving affine center

The live center releases all ten remeasured late factor gradients from near opposition, compared with zero of 30 controls. The generated held joint factor criterion misses under both architectures versus every control. E410 and E411 define the invariant optimizer and independently matched decay needed to isolate the mechanisms. [Matched generated training and HPG receipts](../../scripts/replay_inputs/moving_affine_head/README.md)

## LD02/LD04/LD06-E394 · Test position-normalized matching on fresh frozen alias carriers

On 20 frozen models and 2,880 literal complete contexts, every registered learned or numeric fixed comparison solves zero full literal or key-following families. Alignment's strict row accuracy matches wrong-context keys at 16.91% rounded. It also gets zero of 1,440 complete two-form glossary contexts. The exact symbolic comparator solves every tested literal and individual glossary form. New carrier and readout-pair separation were preserved, and all 20 prediction seals were verified before grading. [Matched fit, transport and results](../../scripts/replay_inputs/alias_metric_readability/README.md)

## LD00/LD10/LD13-E413 · Bound savings from pooling ready layouts

The mask-preserving minimum is subadditive across layouts of the same width and numerical family. If both layout groups are constrained by total occupancy, or both by full-row capacity, pooling two groups saves at most one batch. Complementary groups can save more. Lean checks six statements against the E407 parent output. An independent reachability search checks 65,536 generated input pairs. Exact scores under a cross-layout batch still require a GPU replay. [Checked packing result](../../scripts/replay_inputs/masked_layout_pooling_lean/README.md)

The E413 Joel CPU job 53844182 reproduces all 224 existing E405 per-window family counts. Pooling compatible ready layouts in the exact count reduces full six-layout forwards by 110 per checkpoint, and staged forwards by 46 per checkpoint. The relative staged forward advantage becomes 38.55–40.49% after giving both arms the optimization. The new physical fidelity and timing scout is separate. [Complete seven-reader census](../../scripts/replay_inputs/dream_layout_pooling_census/README.md)

## December 2 research handoff

The report tracks all 14 learning-dynamics work packages and their remaining acceptance criteria. It includes the named-model benchmark scorecard, the exact DREAM repair, the native reading sensitivity runs and the independent optimizer and routing diagnostics. [December 2 research handoff](../../reports/learning_dynamics_dec02/HANDOFF.md)

## LD07/LD10-E412 · Separate the preconditioner and effective weight decay

Both registered UF DSI L4 cells complete and reproduce their first effective optimizer update against the exact reference. With physical decay fixed, centered preconditioning reduces held factor-one loss by 0.1725 in K4 and 0.1577 in dot, while increasing factor-two loss by 0.2088 and 0.1857. The reported paired intervals exclude zero in each respective direction. The joint two-factor and late harm gates miss. The matched decay-only factor effects have magnitudes at most 0.0085; the interaction intervals include zero. The evidence concerns a shared untreated center trace on generated carriers. [Four-arm tests and exact receipts](../../scripts/replay_inputs/affine_optimizer_factorial/README.md)

## LD00/LD10/LD13-E414 · Test actual cross-layout pooling on the two RTX scouts

Both readers reproduce every triplet and action at the same archived mask family. Ready-window reductions from pooling alone are 11.97–12.02% for full scoring and 9.17–9.20% for staged scoring. When both methods receive the stronger schedule, staging saves 38.90–39.16% relative to full, within those two fixed windows per reader. [Exact score checks and clocks](../../scripts/replay_inputs/dream_layout_pooling_scout/README.md)

## E415–E416 · Learning the geometry of retrieval

The first-principles note separates observation limits, shared score feasibility, training identifiability, downstream value and system cost. Three independent proof packages verify finite Bayes and selective coverage envelopes, an exact convex-hull margin alternative, and bipartite score ambiguity. In the five-seed generated pair-coverage study, rank-three strict held cross-pair recovery is 98.02% with coverage and exactly 50.00% across indistinguishable blocked worlds, with a paired gain of 48.02 [47.19, 48.75] points. The experiment holds fit candidate count and marginal exposures fixed. [Research note](LEARNING_THE_GEOMETRY_OF_RETRIEVAL.md) · [Matched study](../../scripts/replay_inputs/retrieval_pair_coverage/CPU_RESULT.md)

### Geometry of the learned adapter output span

At block 16 the update-64 to update-256 output-span affinity is **0.75233 for linear and 0.75238 for SiLU**. At the final checkpoint the matched-seed maps have affinity **0.98608** and the mean across distinct fits within map is **0.19088**. These checkpoint-only results quantify the 64-dimensional output geometry separately from native evidence movements. [Archived checkpoint replay and figure](../../scripts/replay_inputs/adapter_up_subspace_trajectory/RESULT.md)
