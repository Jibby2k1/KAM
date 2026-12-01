# Modular-pair coverage at matched label exposure

This generated CPU study compares a routed-bank arm (K1, 15,457 trainable parameters) with a widened dot arm (T1, 15,424) on addition modulo 31. One literal unordered-pair permutation reserved 396 fit-pool groups and two disjoint splits of 50 groups each for development and final evaluation. The two operand orders of every off-diagonal pair stay together. All fits share the same 50 final groups, and a group counts as correct only when both available orders are correct. Group NLL averages the available orders before giving each group equal weight.

The high condition uses 396 unique fit pairs (79.84% of all 496 groups) and the lower condition uses 347 (69.96%). For each paired seed, the high stream consists of shuffled cycles through the ordered fit rows. The lower stream retains all eligible entries and replaces the others in place with rows of the same modular answer and operand orientation. At each update index and each position in the batch, all four fits for the seed therefore see the same answer and orientation. The input pairs and their repetitions differ. This is a joint coverage and repetition-density contrast at matched ordered label exposure. Parameter matching across the architecture arms leaves compute differences possible. The two fixed scoring ages use 786,432 and 3,145,728 labels per fit, and no earlier fitted checkpoint or result supplied data.

## Fixed final estimates

Each cell gives the high-minus-lower coverage difference, with its 95% crossed percentile interval. The intervals resample the three paired fit seeds and the common 50 final groups. Each draw uses one shared group resample across the drawn fits. The intervals describe this finite probe on one generated split; they give neither an across-split uncertainty estimate nor simultaneous bounds across contrasts. Lower NLL and higher strict accuracy favor a condition.

| Arm and updates | Strict accuracy difference (percentage points) | Equal-group NLL difference (nats) |
| --- | ---: | ---: |
| K1, 6,144 | +6.00 [−28.00, +44.00] | −3.694 [−11.877, +1.529] |
| T1, 6,144 | +20.67 [−2.00, +42.67] | −1.714 [−3.732, +0.759] |
| K1, 24,576 | −24.67 [−46.67, 0.00] | +1.425 [+0.014, +3.038] |
| T1, 24,576 | −7.33 [−26.00, +6.67] | +0.509 [−0.267, +1.678] |

At the late endpoint, strict final accuracy averaged 74.67% versus 99.33% for high versus lower coverage in K1 and 88.00% versus 95.33% in T1. Higher coverage did not consistently improve skill at matched label exposure and the mean signs depended on checkpoint age. All accuracy intervals touch or cross zero. The late K1 NLL contrast had the same unfavorable sign for all three seeds. The architecture-by-coverage intervals cross zero for both metrics at both ages. This study supports a seed- and age-sensitive coverage result within this recipe.

The table gives each fit's development count out of 50 at the six locked ages (0, 1,024, 4,096, 6,144, 12,288, and 24,576), and its final count out of 50 at the two locked scored ages. Each receipt includes group NLL, row accuracy, and fit accuracy at all six development checkpoints.

| Seed | Coverage | Arm | Development counts | Final counts |
| --- | --- | --- | --- | --- |
| 116531 | Lower | T1 | 3, 0, 0, 6, 49, 46 | 6, 47 |
| 116531 | Lower | K1 | 3, 1, 0, 0, 3, 50 | 0, 50 |
| 116531 | High | T1 | 3, 9, 10, 26, 50, 50 | 22, 50 |
| 116531 | High | K1 | 3, 22, 26, 25, 43, 43 | 24, 35 |
| 116537 | Lower | T1 | 2, 1, 6, 18, 44, 45 | 15, 47 |
| 116537 | Lower | K1 | 2, 1, 11, 40, 50, 50 | 35, 49 |
| 116537 | High | T1 | 2, 22, 31, 32, 35, 33 | 32, 34 |
| 116537 | High | K1 | 2, 10, 17, 19, 17, 23 | 21, 27 |
| 116543 | Lower | T1 | 3, 34, 48, 49, 48, 49 | 50, 49 |
| 116543 | Lower | K1 | 3, 45, 50, 50, 50, 49 | 50, 50 |
| 116543 | High | T1 | 3, 28, 45, 47, 47, 48 | 48, 48 |
| 116543 | High | K1 | 3, 30, 43, 47, 49, 49 | 49, 50 |

The Fourier intervention required both high-coverage arms in two of three paired seeds to reach 90% strict development accuracy at both late development ages and 99% fit accuracy at 24,576. Only seed 116543 qualified. No Fourier directions or final ablations were computed. The 24 prespecified acquisition snapshots were evaluated as planned after the checkpoint and direction seal.

## Reproduce

Run `python3 -B verify_public.py` from this directory to check provenance, endpoint and fit receipt commitments, the development decision, and all 32 aggregate contrast coordinates. The original deterministic CPU replay independently evaluated every final snapshot, remade the 16 coverage/exposure interval coordinates using the prespecified bootstrap, and exactly checked 9,437,184 answer-and-orientation matches across the three paired schedules. The aggregate provides the remaining contrasts, exact scalar metrics and bootstrap intervals. This package includes scalar fit and development receipts, final aggregate counts and losses, and SHA-256 commitments. Checkpoints, case-level scores and training logs remain outside the package.

For a fresh run of the archived sources, use Python 3.11, NumPy, PyTorch 2.10.0, and the four pinned public repository sources from `protocol.json`. The original used ARM64, one inter-op thread and two CPU threads per fit, with two concurrent fit processes. Wrapper paths are relative to this package. Numerical equality of regenerated checkpoints across different hardware or library builds is unverified. Run from this directory with a new output directory.

```sh
work=/path/to/new/modular-coverage-work
python3.11 -B run_portable.py "$work" init
python3.11 -B run_portable.py "$work" freeze
for index in $(seq 0 11); do
  python3.11 -B run_portable.py "$work" fit --index "$index" || exit 1
done
python3.11 -B run_portable.py "$work" seal
python3.11 -B run_portable.py "$work" evaluate
python3.11 -B run_portable.py "$work" verify
```

The fit profile spans 25.1–109.7 seconds per fit (median 29.2) under local contention and includes scheduled checkpoint and diagnostic work. The fresh toy preflight and ordered-label manifest record resource and source checks before fitting.
