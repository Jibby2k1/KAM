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
| LD01 | Ready | Reuse the Markov snapshots for acquisition curves and extend to independent diagnostic tasks. |
| LD02 | Running | Reuse saved states in consistent activation coordinates. Prior key spectra use a different definition from centered covariance. |
| LD03 | Pending | Reproduce the modular-addition reference before comparing memory. |
| LD04 | Screen complete | Paired K1 versus T1 missed the practical gate. Compare direct gate and memory interventions. |
| LD05 | Reviewed | Existing [geometry checks](AttentionGeometry.lean) and [frozen Q/K comparison](NONLINEAR_QK_EVIDENCE_BINDING.md) leave the query-geometry learning trajectory open. |
| LD06 | Running | Native [support interventions](FIXED_MEMORY_SUPPORT_ABLATION.md) establish within-bank utility after training. The shared checkpoints let us ask when specialization appears. |
| LD07 | Running | CPU fixtures confirm the direct zero-gate gradient path. The screen records actual gradient and parameter updates. |
| LD08 | Pending | Validate small Jacobian and Fisher examples before large estimators. |
| LD09 | Pending | Measure shared-support overlap, gradient cosine and realized optimizer interactions separately. |
| LD10 | Pending | Reuse parameter traces before curvature estimation. |
| LD11 | Pending | Preserve training multisets in curriculum controls. |
| LD12 | Reviewed | Prior [Phase 6 adaptation](../../reports/phase6/stage4_online_adaptation_profile_adapt2/stage4_online_adaptation_report.md) and frozen routing use distinct evaluation contracts. |
| LD13 | Pending | Confirm decisions with independent seeds and tasks. |

| Experiment | Run identity | Decision |
|---|---|---|
| LD00-E001 | Local CPU and HPG 53579047 | Six unit fixtures and GPU exact training/checkpoint controls passed. |
| LD04-E001 | HPG 53579048 and 53579056 | Twelve complete traces. Continue to causal support and gate tests. |
| LD02/LD06-E001 | HPG 53580807 and 53580808 | Fresh checkpoint diagnostics and inference interventions queued. |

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

All 12 validation curves first beat uniform in a sustained way at update **20**, and none reached the Laplace bigram criterion by update 1,024. Measured synchronized training-step totals were **2.79–3.06 s for the decoders** and **4.63–5.18 s for the bank variants** across seeds, excluding evaluation and tracing. A logical multiply-add proxy under a common 3× backward convention was **0.779, 0.855 and 0.823 TFLOPs** for T0, T1 and either KAM arm. This proxy excludes optimizer, normalization, gathers and implementation costs. Peak allocations were 154–157 MiB. The current result points to learned contextual attention as the dominant contributor in the symmetric-prior screen. Direct causal tests are pending before making a mechanism claim. [Paired episode intervals, acquisition and resources](../../results/general_benchmarks_evidence_loss/ld-markov-trajectory-summary.json) · [Reproducible analysis](../../scripts/summarize_kam_markov_learning.py)

### Exact local results

Lean checks predictive normalization and the direction of a one-count update to a positive posterior row. It also checks that at zero gate the direct expert-coordinate derivative vanishes while the independent gate derivative can be nonzero. The proofs use the posterior weights as inputs and do not establish the correctness of a sampled kernel, a learned Markov circuit or empirical convergence. [Verified statements](LearningDynamics.lean)
