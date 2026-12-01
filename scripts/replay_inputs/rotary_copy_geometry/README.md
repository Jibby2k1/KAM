# LD08-E008 · Rotary known-versus-novel copy geometry

On 384 fresh paired width-80 canvases, the three frozen rotary T4 fits recovered **42.88%** of known codes and **12.67%** of novel codes. The paired gap was **30.21 percentage points [20.83, 40.71]**. The corresponding difference in how strongly real target edits moved the replacement-token margin, relative to matched sham edits, was **+1.969 logits [1.400, 2.925]**. The additive reference remained below the known-code capability floor. [Protocol](protocol.json) · [Aggregate](receipts/aggregate.json)

The equal-norm test missed the registered locality gate. At the first-block final-query residual, structured directions had **−0.00325 logits [−0.00589, −0.00113]** of diagonal task-directed response relative to matched Gaussian directions. The known-minus-novel donor difference was **−0.00334 [−0.01115, +0.00802]** and the recipient difference was **+0.00092 [−0.00034, +0.00261]**, with 97.5% intervals. Both lie within the registered ±0.05-logit band, and the task-directed-versus-random admission failed. The experiment leaves the copy gap unassigned to either axis at this query position and test radius.

Real edit magnitudes and complete-state paths differ. The mean rotary query displacement from a true edit was **1.471 L2** for known codes and **0.0608 L2** for novel codes. In the preselected 64-canvas patch subset, the mean true-edit margin change for known codes was **+2.089 logits** on a full first-block replay, **+0.905** after replacing the final query alone, and **+1.175** after replacing preceding states alone. The novel values were **+0.0415**, **+0.0220**, and **+0.0196**. The preceding-state path bypasses the chosen query tap. Exact replacements use the observed edit magnitude. Equal-norm crosses use a fixed radius and hold every other recipient state fixed. Fisher directions also moved predictive KL slightly more than matched orthonormal random directions in both code conditions. That endpoint measures probability sensitivity independently of the answer-oriented locality test. [Aggregate and complete patch contrasts](receipts/aggregate.json) · [Probe seal](receipts/probe-seal.json)

The test fixes the width, position, high code digit, original context and physical sites. Each edited site has the same token replacement under both the known and novel code. The outcome is conditional on the eight registered lag mappings, three paired seeds and the first-block query intervention. It gives no account of attention weights or the full internal mechanism.

## Verification and replay

The first attempt passed all model-forward checks and stopped in aggregation when NumPy rejected subtraction of Boolean success arrays. The retry cast those arrays to float before taking signed paired differences. The attempted code can be reconstructed byte for byte by reversing the one verified source change. Both runs sealed the same probe, confirmation and direction commitments. The successful run took 32.78 CPU seconds, and the public replay check needs only Python's standard library and the adjacent public parent package. [Failure and retry history](receipts/failure-retry.json) · [Safe file commitments](SHA256SUMS)

~~~sh
python3 -B scripts/replay_inputs/rotary_copy_geometry/verify_public.py
~~~

A full authorized rerun needs the exact original rotary-copy tree and its contextual-Q/K parent tree. Use the prior [rotary-copy replay instructions](../contextual_qk_rotary_copy_transfer/README.md) to reconstruct those trees and their pinned dependencies. The runner checks the known parent manifest, six fit receipts and final checkpoint digests. It uses the six already fitted checkpoints at update 1,024 and regenerates the old input streams in memory for disjointness checks. It creates the new confirmation panel only after passing and sealing the probe. The original and new model, optimizer and per-case tensors stay in private scratch.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python3.11 -B scripts/replay_inputs/rotary_copy_geometry/geometry.py \
  --original "$ROTARY_COPY_RUN" --geometry "$CONTEXTUAL_QK_PARENT" --work "$FRESH_PRIVATE_OUTPUT"
~~~
