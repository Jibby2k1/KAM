# A signed reliability update learns to revise a belief

When a report contradicts a stored belief, its reliability should determine how far the prediction moves. A seven-parameter recurrent gate given the product of report sign and reliability log-odds learned that update from next-state labels. Against a seven-parameter additive gate with the same recurrent backbone, the signed product reduced held log loss by **0.04407 [0.04299, 0.04515] nats per prediction** on three unseen combinations of reliability and revision rate. All five paired seeds improved. The gain exceeded the registered 0.01 threshold. [Protocol](PROTOCOL.md) · [Trajectory and edit figure](../../../docs/demo/media/reliability-filter-learning.png)

| Excess loss above the exact filter, nats per prediction ↓ | Seen combinations, fresh histories | Held combinations | Beyond fit range |
| --- | ---: | ---: | ---: |
| Signed product | **0.00025** | **0.00022** | **0.00120** |
| Additive gate | 0.04494 | 0.04429 | 0.07658 |
| Scalar GRU | 0.01467 | 0.01646 | 0.05938 |
| Fixed forgetting | 0.01193 | 0.01177 | 0.01723 |
| Latest report alone | 0.07638 | 0.08280 | 0.11595 |

Regret is the expected Bernoulli next-state log loss minus the exact filter's loss, computed conditional on each observed prefix. The filter knows the data-generating rule. The trained models see both the report reliability and hazard and train on sampled latent next-state labels. The six fit combinations, three held combinations, and joint shift of hazards, reliability, and sequence length are chosen in advance. The held combinations use 1,728 independently drawn 24-report histories. The joint shift uses 1,728 histories of length 48. The primary interval pairs training seeds. The fixed-seed history interval for the same comparison is **[0.04266, 0.04554]**. The 20-parameter GRU is a secondary control with a different update rule and compute.

The signed gate reached regret below 0.01 at the first observed checkpoint of 64 updates and finished at **0.00022 [0.00011, 0.00032]**. The isolated joint shift comparison was **0.07538 [0.06116, 0.08960]** against additive and **0.05818 [0.05154, 0.06482]** against GRU. The joint shift intentionally changes several dimensions at once. These numbers describe the observed trajectory and the specified generator.

## What the learned state does when a report changes

The edit keeps the same contradictory symbol and every other input, and changes that report's reliability from 0.50 to 0.90. Across 1,024 paired histories, the exact filter moves the immediate forecast **35.66 percentage points** toward the report. The fitted signed gate moves **36.17 [35.37, 36.97]**. The GRU moves **38.46** and retains more of the effect through later reports. The additive gate's signed mean moves **0.018 points**. This average can conceal individual changes that cancel across report signs.

Removing the signed-reliability coefficients at frozen weights leaves **zero** reliability response and raises held-combination regret to **0.17219**. Retaining just those coefficients and the fitted recurrent transition restores **36.05 [35.24, 36.85] points** and keeps regret at **0.00027**. The strict zero response follows from eliminating the gate's path for changing confidence. This is a precise necessity and sufficiency test within the fitted scalar architecture. The upper-right figure holds the prior history fixed while varying reliability and measures the fitted update surface. It describes the geometry along that controlled slice.

For a report sign $s\in\{-1,+1\}$ and reliability $r$, the Bayesian observation adds $s\log(r/(1-r))$ to the prior log-odds. The additive control can change its output with reliability, but the change in its observation log-odds is the same for both signs at a fixed prior. Lean verifies that the four-point contrast is zero for any additive rule and equals twice the confidence-logit gap for the product. The largest additive error on the four corners is therefore at least half that gap, and the midpoint rule attains the bound. A separate Lean proof checks the neutral observation and the exact forecast difference under the hazard step. These local statements do not bound a generic GRU or establish convergence. The task uses known report reliabilities and a generated two-state process. It isolates an observation update rather than a KAM query–key score. [Interaction proof](SignedReliability.lean) · [Filter proof](ReliabilityFilter.lean)

## Reproduction

The fixture verifies the exact filter against hidden-path enumeration and checks that the product model can express it. HPG GPU fixture **54315201**, fit array **54315202**, and held array **54315203** completed on UF DSI L4s with exit 0:0. No Bala GPUs were used. Each of 15 fits uses 1,179,648 targets. The CPU replay reran every fit and held evaluation independently, matched the panel hashes and decisions, and reproduced the paired contrasts to within **0.000011 nats per prediction** across seed and panel comparisons. [CPU summary](cpu-summary.safe.json) · [GPU receipts](rows.safe.json.gz) · [Source hashes](SOURCE.sha256) · [Lean audit](lean-signed-verification.txt)

Use an empty `CHECKPOINTS` path and Python with NumPy, PyTorch and Matplotlib. Omit `--cpu` on a CUDA node. The held command verifies each frozen checkpoint before reading it.

```sh
mkdir "$CHECKPOINTS"
python -BWerror run.py fixture "$CHECKPOINTS" 83113 --cpu
for seed in 83113 83117 83131 83137 83143; do
  python -BWerror run.py fit "$CHECKPOINTS" "$seed" --cpu
done
for seed in 83113 83117 83131 83137 83143; do
  python -BWerror run.py held "$CHECKPOINTS" "$seed" --cpu
done
python -B report.py "$CHECKPOINTS" summary.safe.json
python -B plot.py summary.safe.json reliability-filter-learning.png
```
