# Held answer loss for a fitted key-energy residual

The fitted key-energy residual missed the prespecified practical-win criterion on 96 held MuSiQue questions. Its mean gain was **−0.0033657938 nats/token versus affine** and **+0.0002284315 nats/token versus stock**. The paired 97.5% upper bounds were **+0.0006015837** versus affine and **+0.0014232165** versus stock, both below the **+0.01 nats/token** target. [Frozen criteria](../FROZEN_EVALUATION.md) · [Held assessment](assessment.safe.json)

## Matched design and coefficient calibration

The model was frozen Meta Llama 3 8B Instruct (`uf-hpg-2024-04-19`). Each arm could add a single centered score direction to query head 0 in layer 16 at the position predicting each gold answer token. The affine comparator used the stock-attention-weighted projection of the diagonal quadratic key-energy feature onto the prepared-key affine score span. The residual arm used its orthogonal component. The explicit untied arm used the whole energy feature with an independently fitted scalar. The three arms shared the same scalar grid, `[-0.25, -0.125, -0.0625, 0, +0.0625, +0.125, +0.25]`. At each grid level within a view, they shared the realized score RMS under stock attention and a common pointwise cap of 0.5. A zero coefficient gives stock. [Grid implementation](../build_fit_tape.py) · [Selection implementation](../fit_loss_grid.py)

The fit role comprised 64 questions from the 2WikiMultiHopQA publisher train split. Each of three fit seeds sampled 64 fit questions with replacement using the same draw for all arms. Minimum resampled fit loss selected each coefficient. Eight independently qualified MuSiQue questions supplied the development diagnostic. The held outcome used 96 separately qualified MuSiQue questions. Both project MuSiQue roles came from the publisher train split, and exposure in backbone pretraining is unknown. The selected coefficients were sealed before held scoring. [Fit cohort qualification](../cross_source_fit_qualification.safe.json) · [MuSiQue qualification](../holdout_qualification.safe.json) · [Coefficient seal](selection.safe.json)

The owner-local audit verifies all three ordered source lists, role disjointness, and the exact reconstruction of the sealed selections. Slurm records completion of the selection job at 12:17:48 Eastern, before the first labeled held job began at 12:22:39. The nominal RMS levels 0.125 and 0.25 have identical realized candidate RMS on all questions because of the cap. The nominal 0.0625 and 0.125 levels also coincide on 29 of 64 fit, 2 of 8 development and 30 of 96 held questions. These counts include unissued held levels. The physical fits therefore describe the capped grid. [Source-binding and dose audit](binding.safe.json) · [Slurm receipts](../SCHEDULER.tsv)

| Fit resample seed | Affine coefficient | Residual coefficient | Untied coefficient | Development NLL affine / residual / untied |
| --- | ---: | ---: | ---: | ---: |
| 781811 | +0.0625 | +0.1250 | 0 | 3.250231 / 3.262037 / 3.270723 |
| 781813 | +0.0625 | 0 | 0 | 3.250231 / 3.270723 / 3.270723 |
| 781829 | +0.0625 | 0 | +0.0625 | 3.250231 / 3.270723 / 3.256378 |

## Held results

The endpoint is teacher-forced answer NLL. Each question averages its gold answer-token losses over both mirrored passage orders. The reported mean then gives each question equal weight and averages over the three fits. The 96 questions supplied 514 target positions across the two views. *Gain* is baseline NLL minus edited NLL in nats per answer token under this question-macro average, so a positive comparison favors the residual. [Held assessment](assessment.safe.json)

| Arm | Held NLL ↓ | Gain over stock ↑ | Target correction | Predictive forward KL | Mean issued score RMS | Terminal-logit change fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 2.3395659325 | 0 | 0 | 0 | 0 | 0% |
| Affine | 2.3359717071 | +0.0035942254 | 0.0039337153 | 0.0003394900 | 0.055054 | 100% |
| Key-energy residual | 2.3393375009 | +0.0002284315 | 0.0003164108 | 0.0000879793 | 0.019458 | 33.33% |
| Explicit untied energy | 2.3381873096 | +0.0013786229 | 0.0014937073 | 0.0001150844 | 0.018351 | 33.33% |

For stock output probabilities $P$, edited probabilities $Q$, actual terminal logit changes $\delta$, and gold token $y$, the exact gain is $\delta_y - \mathbb E_P[\delta] - D_{\mathrm{KL}}(P\mathbin{\|}Q)$. The residual saved 0.0002515107 nats/token of predictive KL relative to affine and surrendered 0.0036173045 nats/token of target correction. This yields the observed 0.0033657938 nats/token deficit. Issued RMS and terminal-logit change fraction average over questions and fits, including zero choices. The tied direct-radial and expanded-score canary matched terminal logits exactly, with maximum attention-probability discrepancy $1.55\times10^{-24}$. The maximum BF16 write reconstruction error was 0.002152 against a 0.05 tolerance. [Held assessment](assessment.safe.json) · [Scoring and intervention checks](../build_fit_tape.py)

| Residual versus | Mean gain | 97.5% paired question interval | 97.5% crossed interval | Per-fit gains in seed order |
| --- | ---: | ---: | ---: | ---: |
| Affine | −0.0033657938 | [−0.0073098305, +0.0006015837] | [−0.0074943479, +0.0006701809] | −0.0029089307 / −0.0035942254 / −0.0035942254 |
| Stock | +0.0002284315 | [−0.0009536312, +0.0014232165] | [−0.0014111965, +0.0023726003] | +0.0006852946 / 0 / 0 |
| Explicit untied energy | −0.0011501913 | [−0.0024863642, +0.0001605049] | [−0.0054302394, +0.0020862802] | +0.0006852946 / 0 / −0.0041358687 |

Both percentile intervals use 20,000 bootstrap draws and pair arms within each shared question and fit. The primary interval averages over the selected fits and resamples whole questions, keeping both orders and all target tokens together. The crossed summary also resamples the three selected fits independently of questions. It describes sensitivity to those three fit-document resamples from one frozen checkpoint. [Bootstrap implementation](../fit_loss_grid.py)

The gate required paired lower bounds strictly above +0.01 against both stock and affine, plus positive gains in every fit against both. The affine comparison was negative in all three fits, and the stock comparison had one small gain and two exact ties. The protocol therefore gives no trigger to scale this one-coefficient residual experiment. The result is specific to the qualified cohorts, checkpoint, query head, feature and fitting rule. [Frozen criteria](../FROZEN_EVALUATION.md) · [Held assessment](assessment.safe.json)
