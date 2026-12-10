# Causal readout of retained and discarded memory directions

The rank-16 selector did not clearly improve prediction. This study
tests the geometry directly by replacing the common post-attention
state with matched positive and negative doses along six directions.
They are the actual A–B displacement, the energy and unit-vector
rank-16 projections, their respective complements, and a fixed
signed permutation. An identical-midpoint control measures zero
change. The same suffix follows both doses of each direction.
All doses apply to the local sequence at the audited layer, so the
responses include effects carried through earlier positions.
[Previous selector study](KV_LOCAL_DIRECTION.md)

For each observed next token, the signed response picks a branch
of the **unperturbed exact memory swap**. We then score that choice
with the exact swap's log-probability difference. This measures how
well a direction reproduces the better choice in hindsight. An
exploratory short-reference expectation removes the observed token
from the decision and keeps it in the scoring rule.

## Numerical controls

The original BF16 half-separation left only 2.31% of web and 2.95% of
New Zealand pairs eligible under the joint norm and direction checks.
The original split contraction also failed archived parity on several
small New Zealand batches. We restored the archived expanded branch
contraction. A separate calibration run used only the local residual
inputs to select the smallest candidate multiplier that retained at
least 80% both on the local path and at target positions. It chose
**32×** with **95.2%** target eligibility. This amplitude checks a
large finite displacement. The unamplified FP32 continuation is a
separate numerical check with the same BF16 anchors.

Lean verifies exactly what the symmetric difference guarantees.
Even terms cancel, whereas odd higher-order effects can remain at
finite dose. A mixed cubic term can be visible under a joint
perturbation while either component alone has zero effect. The
retained and discarded readout effects therefore need their own
measurements. [Lean proof](SymmetricReadout.lean) · [Axiom audit](SymmetricReadout.audit)

## The discarded directions preserve more predictive effect

![Hindsight readout under amplified equal-sized BF16 perturbations on web and New Zealand report text](../demo/kv-subspace-bf16.png)

| BF16 32× complement comparison | Web gain | New Zealand gain |
| --- | ---: | ---: |
| vs retained direction | +0.000521 [0.000321, 0.000740] | +0.000361 [0.000166, 0.000543] |
| vs signed permutation | +0.000429 [0.000257, 0.000596] | +0.000539 [0.000344, 0.000741] |

Gains are nats/token. Paired intervals resample whole web hosts or
reports and adjust for the three frozen contrasts. The exact replay
matches all **46,080** archived web and **16,384** archived report
utilities bitwise. The matching gate admits **43,967** and **15,716**
paired positions. The median relative dose error is below 0.015%
on both panels. Retained versus permutation is unresolved on both
panels in the amplified BF16 replay. [Amplified BF16 aggregate](kv-subspace-bf16.json)

![Hindsight readout at original dose in the FP32 continuation on both sources](../demo/kv-subspace-fp32.png)

At the original half-separation with an FP32 suffix, the discarded
directions recover **95.9%** of hindsight utility on web text and
**95.2%** on New Zealand reports. The retained rank-16 direction
recovers **14.4%** and **25.9%**, respectively. The complement beats
both the retained direction and the permutation under the frozen
contrasts. The same two comparisons stay positive on both sources
when the perturbed responses are evaluated against the archived
BF16 exact-swap outcomes. These measurements use the observed next
token to read the perturbation. The short-reference expectation
along the complement does not recover the effect.

The exact endpoint preference itself changes substantially with
suffix precision. Its sign agrees between BF16 and FP32 on **51.4%**
of web pairs and **50.3%** of report pairs. The average absolute
margin falls from **0.01227 to 0.00104 nats** on web text and from
**0.01280 to 0.00103** on reports. For the largest 1% of FP32
margins, agreement rises to **75.5%** and **78.7%**. The full suffix
precision changed together, so the experiment does not locate which
operations account for the drift. [Original-dose aggregate](kv-subspace-fp32.json) · [Endpoint precision aggregate](kv-subspace-precision.json)

HPG jobs **55163033**, **55163523**, **55163928**, **55163954**,
**55164039**, and **55164089** completed the basis, dose lock,
amplified replay and scoring, and original-dose replay and scoring
without Bala GPUs. The original pilot **55163097** and rejected
audit **55163338** are kept as numerical fidelity receipts.
