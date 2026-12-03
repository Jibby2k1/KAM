# E584 outward fractional ceiling on E569 geometry

Run E577's candidate-space dual bound on the two separate E569 fit-history target moments, using E569's original anchors, candidate pool and integer quotas. The optimizer proposes trial coefficients only. No maximizing subset is formed. Coefficients, quota supports and target vectors never appear in the receipt.

## What is enclosed

For a fixed rounded input pair $(P,Y)$ from the original projection path, define the **exact real** raw Gram $L=(PP^\mathsf{T})\odot(YY^\mathsf{T})$ and its ridge Schur complement. These definitions hold the reproduced binary64 feature entries fixed. They do not bound upstream differences from exact-real normalization or SVD. The original E569 numeric summaries replay as an independent identity check.

- Split rounded dyadic integers into two 20-bit limbs. int64 matrix multiplication forms each limb-product exactly within the enforced inner-dimension bounds. The integer sums used for float conversion fit in the binary64 integer range. Recombine with outward elementary operations. For per-entry quantization errors bounded by $e_A,e_B$, the exact dot error is bounded by $e_A\|B_q\|_1+e_B\|A_q\|_1+n e_Ae_B$.
- Given true block entries $(A,C,F)$ with anchor ridge $A\succeq\lambda I$ and an arbitrary computed $X$, write the true Schur complement as
  $S=F-C^\mathsf{T}X-X^\mathsf{T}(C-AX)-(C-AX)^\mathsf{T}A^{-1}(C-AX)$.
  Bound entrywise raw-Gram errors in its variational term by $\delta_L(1+\|X_i\|_1)(1+\|X_j\|_1)$. The solve-residual correction has absolute entry bound $\|E_i\|_2\|E_j\|_2/\lambda$. The solver itself needs no guaranteed convergence or backward error.
- For any trial $D$, enclose $KD$ using the Schur radii and each coefficient column's $L_1$ norm. Use outward sums/products for $d_t^\mathsf{T}Kd_t$ and $\operatorname{mean}_t(B_{ti}-(KD)_{it})^2$. Sum the largest quota values using sorted scalar upper endpoints. Monotonicity makes their sum an upper enclosure even if numerical intervals overlap at the cutoff. A separate lower-endpoint sort encloses the value from below.
- The minimum evaluated upper over zero, uniform, smoothed and full-pool trials is always a valid upper on the fractional optimum. The scaled fixed fractional choice $x_i=q_g/|g|$ gives a lower via the exact variational expression $2\langle B,D\rangle-\langle D,KD\rangle-\lambda\sum_{i:x_i>0}\|D_i\|^2/x_i$, averaged across targets. Here $D$ is zero where $x_i=0$. An arbitrary $D$ in that expression gives a lower bound on the gain at the stated exact rational exposure vector. This brackets the fractional optimum, and the upper also bounds every integer design. The lower can exceed every integer design's gain.

The interval code assumes standard round-to-nearest IEEE binary64 elementary arithmetic and exact finite int64 operations within its enforced range and dimension caps. Floating solve and eigensolver outputs are only trial values. Intervals depend neither on measured agreement between solvers nor on a claimed end-to-end SVD precision.

## Interpret the .02 comparison

Compare the upper to the recorded hash scalar plus .02 **within the same target moment**. E569's safe aggregate gives that scalar. Its ideal same-roster gain error was not bounded. An exact ideal-relative exclusion requires a separately justified ideal hash lower bound above the receipt's stated threshold, or the unconditional absolute exclusion when the upper lies below .02. A fractional lower above the archived threshold shows that this relaxation cannot exclude the registered improvement relative to that scalar. Integer feasibility remains open either way unless the upper excludes it. E545's recorded negative result stays intact and there is no confidence interval for a fresh population.

## Generated replay

Use Python 3.11 or newer with NumPy, SciPy and threadpoolctl. The exact fixture checks cancellation and integer-limb limits, 72 arbitrary trial enclosures on exact Fraction Schur complements, an integrality gap, an optimizer improvement, and full synthetic 235/849/261/128/128 shape. Only the previous safe aggregate and exact source modules are read.

    ./check.sh /absolute/E569/source /absolute/E569-safe.json python3.11

## Owner-only invocation

Use only the already authorized in-place E569 fit location. The outer scheduler or wrapper supplies a 900-second timeout. Authenticated source paths and the result path are canonical and absolute. The program emits the safe digest only.

    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 timeout 900 \
      python3 -B owner_e584.py --stage-sha256 E584_STAGE_MANIFEST_SHA \
      --e569-source /absolute/E569/source --e569-safe /absolute/E569/aggregate.safe.json \
      --e545-source /absolute/E545/source --e545-safe /absolute/E545/aggregate.safe.json \
      --e539-source /absolute/E539/source --e539-safe /absolute/E539/aggregate.safe.json \
      --e525-v2-source /absolute/E525-v2/source --e525-safe-stop /absolute/E525/fit-geometry.safe.json \
      --existing-approved-plan /absolute/inherited/fit-plan.private.json \
      --output /absolute/fresh-owner-output/aggregate.safe.json

The source preparation invokes neither this command nor the owner artifact loader. Protected role data and raw outcomes remain closed.
