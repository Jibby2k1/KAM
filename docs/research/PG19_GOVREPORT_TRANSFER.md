# Does longer book training improve report perplexity?

Both live-token selectors improved on held-out PG-19 book text after 1,024 matched continuation updates. The top-four advantage was 0.127% and missed the practical threshold. Evaluate the same initial and final snapshots on all **200** publisher GovReport texts at 8K, scoring the **2,047,873** locked next-token targets. The government reports come from outside the continuation corpus. The frozen base model may have seen public text from either source. [Completed PG-19 study](LIVE_SELECTOR_TRAINING_SCALE.md#corrected-validation-and-sealed-test) · [Independent GovReport dataset and target schedule](GOVREPORT_PERPLEXITY.md)

For each of the three paired fit seeds, score four cells: soft and top-four, before and after book training. Use the same frozen Llama 3 8B Instruct, full Flash backbone, explicit adapter calculation, and causal context windows as the independent report benchmark. Load both steps into the same model process on the same RTX device, counterbalance order and exit autocast before loading the next weights. Pin every initial and final checkpoint to its already completed PG-19 test receipt, the original fit receipt, and the validation selection. Run a 12-report stability pilot with a replayed first checkpoint to check that reloading recovers the original state and scores. That pilot writes no corpus endpoint and changes no setting.

Compare each policy's final minus initial perplexity on the full paired report panel. A useful transfer gain requires **at least 1% lower perplexity**, a paired report-bootstrap upper bound below zero, and an improvement in at least two seeds. Also report the final top-four minus soft gap and difference in the gaps, with the original 1% relative and 0.5% widening gates. Report checkpoint identity, distributions by report width and runtime per scored token. This comparison tests the effect of added matched book exposure at a fixed inference budget. Neither architecture uses a sparse production kernel in this study.

## Full held-out GovReport results

On all **2,047,873 scored targets across 200 reports**, both live adapters passed the locked 1% transfer gate. The checkpoint comparison uses the identical scorer, target counts and 8K windows for every snapshot. The earlier snapshot reproduced its original 8K panel endpoint in the pilot.

| Live selector | Initial perplexity | After 1,024 continuation steps | Paired change [95%] |
|---|---:|---:|---:|
| Soft | 6.1275 | 6.0392 | −1.440% [−1.491%, −1.389%] |
| Top four | 6.1330 | 6.0417 | −1.488% [−1.543%, −1.431%] |

Both transfers favored the continuation in all three seeds and each of the three report-length bands. The final top-four checkpoint averaged **0.041% [0.018%, 0.065%] higher** perplexity than the soft run. The change in hard-minus-soft relative loss was **−0.049% [−0.072%, −0.026%]**, below the widening threshold and with one opposite seed. Timed GPU scoring ran at about 4,873–4,909 scored targets per second with the same 19.07 GiB peak allocated memory across snapshots and policies. Additional book training transferred to report text for both adapters. The selector comparison remained small and missed its separate gate. [Signed comparison](../../results/general_benchmarks_evidence_loss/govreport-scale-transfer-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/govreport-scale-transfer-scheduling.txt)
