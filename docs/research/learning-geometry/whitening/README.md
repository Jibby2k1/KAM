# Does the Fisher advantage survive input whitening?

**Yes on the mixed axes, by a much smaller margin.** At the final update the Fisher direction saved **138.247 millinats** per prediction against plain gradient descent on badly scaled inputs. After one fixed whitening transform, the lead was **0.574 [0.467, 0.695]**. It was positive in all 16 paired seeds. On the equal-scale control, plain gradient descent finished slightly ahead.

This is a small synthetic test of a linear retrieval query. It gives a particularly direct reason to control for representation when comparing optimizers. Plain gradient descent in whitened coordinates already applies the inverse input second moment to the gradient in the original coordinates.

![Fisher leads on the original and diagonally scaled mixed inputs. Full whitening brings the ordinary gradient much closer.](whiten.png)

## What changed?

An eight-dimensional context selects among twelve Gaussian keys. A fixed teacher matrix defines the true answer probabilities for that seed. We stretched the learner's input coordinates by scales from 1 down to 1/16, then mixed the axes by a fresh random rotation per seed. Separate checks kept those unequal axes aligned or gave every axis equal scale. The correct distribution and the attainable forecasts stayed the same across all nine cells of a seed.

The first batch of 1,024 **unlabeled training contexts** determined a fixed transform. Diagonal scaling sets each axis's root second moment to one. Full whitening also removes empirical correlations on that batch. Neither uses the labels or held examples. The 16 seeds used distinct teachers and rotations. Each rotation remained fixed throughout its replicate.

![An analytic two-dimensional example. A 45-degree rotation leaves the diagonal correction blind to the elongated direction. Full whitening produces an isotropic reference.](geometry.png)

The diagram is a two-dimensional illustration. The actual eight-dimensional input second moment had mean condition number 254.2 in the mixed setting, 171.0 after diagonal scaling and 1.0 after full whitening on the first batch. The [worked derivation and Lean proof](MATH.md) explain the exact change of coordinates. At zero logits the expected model Fisher after whitening is proportional to the identity conditional on those first-batch contexts. The later realized Fisher can differ.

## How much was learned at the same movement budget?

The original Adam run defines a separate budget for each seed, geometry and update. We matched the **actual mean KL from old predictions to new predictions on that training batch**. Each candidate moved from its own current parameters. Adam in transformed coordinates used its own evolving moments and a rescaled step. The Fisher direction used the exact model covariance of the score features plus a ridge of 0.001 times its mean diagonal. No label-gradient outer product was substituted for that covariance.

Every arm began at zero, with mean held excess loss 365.859 millinats, and received 64 batches of 1,024 freshly sampled training labels. Held excess is the KL from the complete teacher distribution to the model on 4,096 independent contexts per seed. Lower is better. The two right columns give mean movement per update. All entries are millinats per prediction.

| Mixed inputs | Direction | Mean 1–8 | Step 8 | Mean 1–64 | Step 64 | Training KL | Held KL |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Adam | 272.662 | 226.189 | 143.501 | 77.926 | 0.33846 | 0.33582 |
| Original | Gradient | 274.292 | 232.891 | 181.348 | 139.338 | 0.33846 | 0.33309 |
| Original | Fisher | 194.114 | 111.690 | 39.192 | 1.092 | 0.33846 | 0.33763 |
| Diagonal | Adam | 267.401 | 218.331 | 135.549 | 70.707 | 0.33846 | 0.33595 |
| Diagonal | Gradient | 262.073 | 214.940 | 160.285 | 116.347 | 0.33846 | 0.33231 |
| Diagonal | Fisher | 194.113 | 111.687 | 39.188 | 1.090 | 0.33846 | 0.33766 |
| Full | Adam | 217.573 | 140.123 | 50.528 | 4.162 | 0.33846 | 0.33354 |
| Full | Gradient | 197.443 | 116.635 | 42.421 | 1.661 | 0.33846 | 0.32639 |
| Full | Fisher | 194.082 | 111.641 | 39.158 | 1.087 | 0.33846 | 0.33777 |

## Decisions fixed before scoring

The primary rule required lower paired 95% endpoints above zero against **both** controls, for **both** final loss and average post-update loss. The original and fully whitened conditions both passed. Positive numbers favor Fisher.

| Mixed inputs | Comparator | Fisher saving at step 64 | Fisher saving averaged over 64 updates |
|---|---|---:|---:|
| Original | Gradient | +138.247 [127.278, 149.991] | +142.155 [132.482, 152.408] |
| Original | Adam | +76.834 [68.912, 85.055] | +104.309 [95.866, 113.295] |
| Full | Gradient | +0.574 [0.467, 0.695] | +3.263 [3.069, 3.484] |
| Full | Adam | +3.075 [2.494, 3.698] | +11.370 [9.845, 13.021] |

The separate strong-attenuation rule **failed**. It required upper 95% endpoints below zero for the whitened advantage minus one tenth of the original advantage, for all four comparisons. The time-average comparison against Adam was +0.939 [−0.821, +2.842]. The other three cleared that margin. Both endpoint advantages shrank by more than 95% in point estimates.

The geometry checks sharpen the interpretation. For plain gradient descent, full whitening saved 114.686 [104.051, 126.242] against diagonal scaling on mixed axes, but cost 0.251 [0.167, 0.379] on aligned axes. On already equal axes its advantage over diagonal scaling was 0.003 [−0.006, +0.013]. On equal axes with full whitening, Fisher beat gradient at step eight by 5.499 [5.251, 5.778] and lost at step 64 by 0.028 [0.006, 0.049]. Each geometry has a different Adam budget, so compare methods **within** geometry.

## Where did the last 0.574 come from?

For any realized change in logits, the held loss change is exactly the first-order term plus the old-to-new predictive KL. The [accounting check](account.py) sums those terms over all 64 updates on fully whitened mixed inputs. Relative to gradient descent, Fisher's first-order terms saved **1.302 [1.216, 1.390]** millinats. Its greater movement on held examples offset **0.728 [0.678, 0.780]**. The two contributions leave the observed **0.574**.

This accounting is descriptive. The optimizers visit different states. It does not isolate a causal contribution from direction alone or match held movement. Fisher also solves a 64 × 64 system each step, while full whitening needs one 8 × 8 eigensolve. The data establish a difference at equal training movement. They leave wall-clock efficiency, other schedules, natural language and larger architectures open.

## Audit and reproduction

The [protocol](PROTOCOL.md) fixes all decisions. The [aggregate](WHITEN.json) includes per-seed endpoints, mean curves, pointwise bands, held movement and contrasts. Intervals are unadjusted paired percentiles from 24,000 resamples of the 16 complete seeds. They represent variation over these synthetic replicates.

All nine GPU cells matched their per-seed latent data digests. The largest budget mismatch was $4.01\times10^{-13}$ nats or less across 27,648 method updates. The exact finite-step identity held within $1.05\times10^{-16}$ nats and every cubic error bound passed. An independent direct-index bootstrap checked 954 estimates and bounds within $5.7\times10^{-14}$ millinats. A separate CPU replay with automatic differentiation and PyTorch Adam matched the three original-coordinate runs for seed 4941 within $1.12\times10^{-16}$ nats on losses and training and held movement. The CPU and GPU environment data digests differed, so this last check establishes numerical agreement only.

From this directory, the public aggregate and illustration require NumPy and Matplotlib.

```sh
python plot_whiten.py
python plot_geometry.py
python account.py
```

To regenerate the study, use a new copy of the directory with PyTorch, NumPy and a CUDA GPU. The original cells ran in float64 on RTX PRO 6000 Blackwell Server Edition cards with PyTorch 2.8.0+cu128. Different software and hardware can affect random streams and roundoff. Each cell writes a new file and rejects overwriting an existing run. Separate GPUs can run the nine cell IDs concurrently.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python fixture.py
for cell in 0 1 2 3 4 5 6 7 8
do
  python whiten.py "$cell"
done
python reduce.py . replay.json
python verify.py . replay.json
python plot_whiten.py replay.json --outdir replay_figures
```

The distributed input manifest pins the portable [study code](whiten.py), [fixture](fixture.py) and protocol files. The scheduler wrapper is omitted. The [reducer](reduce.py) checks pairing and all finite-step identities. The [independent verifier](verify.py) checks the bootstrap directly and runs the CPU Adam reference. The [learning figure](whiten.pdf) and [analytic illustration](geometry.pdf) are also available as vector PDFs.
