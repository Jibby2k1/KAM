# LD01/LD07-E136 · Width-64 factored copy addresses with correlated distractors

Double the candidate count to 64 and withhold 16 of an 8 × 8 high/low code grid. Each code identity occurs in six known and two held combinations. Adjacent candidate symbols are dependent because each copies its predecessor with probability 0.60 and otherwise independently redraws from eight symbols. Training corrupts 15% of answers to a uniformly different symbol. The analytic observed-answer match rates are 0.85 at the true site and 0.56 at an adjacent site. [Protocol and width rule](protocol.json) · [Generator and gradient checks](receipts/preflight.json)

Both log-loss fits use the same 48 streams, initialization, 16 examples per known code and 1,024 Adam updates. The warm schedule preserves the initial nominal Gaussian width relative to the candidate span, retains the earlier log-annealing fractions, and ends at the same one-bin nominal width as the fixed arm. The deterministic direct comparator uses the same noisy symbol observations and takes the median over the 24 valid three-corner completions for each held code. All three predictions were sealed before generating the 98,304 clean held contexts. [Earlier width-32 study](../factored_address_objective_cross/README.md) · [Fit seal](receipts/fit-seal.json) · [Held input seal](receipts/test-input-seal.json)

| Method | All 16 exact | Known addresses | Held addresses | Clean held answers | Conditional answer PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed narrow log loss | 0/48 | 25.30% | 19.92% | 36.39% | 24.334 |
| Broad-to-narrow log loss | 13/48 | 90.10% | 89.71% | 92.01% | 1.972 |
| Direct rectangles | 48/48 | 98.87% | 100.00% | 100.00% | 1.018 |

The broad-to-narrow schedule gains **27.08 points [14.58, 39.58]** in all-16 recovery and clears the paired improvement and known-code floors. The combined transfer gate fails. Complete recovery is below **50%**, held-address accuracy is below **90%**, and the worst held codes at **31.25%** miss the **75%** floor. The warm-versus-direct all-16 contrast is **−72.92 points [−85.42, −60.42]**. Both registered direct-comparator noninferiority checks miss. [All decisions and simultaneous held-code intervals](receipts/aggregate.json)

The two weakest codes share the low-address high identity, with one at the first candidate and one four bins in. Warm exactness across the two end addresses is **65.63%** after clipping and **64.58%** before clipping. Clipping corrects one address and changes zero all-16 outcomes. Wrong addresses still produce correct clean answers for **2.30%** of all warm held rows. The answer-token score is conditional on this eight-symbol experiment. Width and context dependence change together.

## Verify and replay

The public verifier checks the safe archive, the preceding experiment's commitments, and all registered decisions with the Python standard library. The numerical run uses one CPU worker and NumPy 2.4.6. An authorized rerun writes fresh per-stream fit outputs to its private destination. The phases independently verify that both fits sealed before generation of the held contexts.

~~~sh
tool=scripts/replay_inputs/factored_address_markov_scale
python3.11 -B "$tool/verify_public.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python3.11 -B "$tool/markov_scale.py" fit --work "$FRESH_PRIVATE_WORK"
python3.11 -B "$tool/markov_scale.py" test --work "$FRESH_PRIVATE_WORK"
~~~
