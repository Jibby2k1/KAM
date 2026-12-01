# Frozen readers on NOAA wind and support revisions

All readers see the same four Forecast/Advisory excerpts at the two tested cutoffs. The storm and forecast-valid instant stay fixed. The correct supporting edition changes in both the stable- and changed-wind cases. The independent lookup checks which matching version had been issued by the cutoff, then returns the displayed wind or identifies the displayed advisory. The split, support labels and all 928 input views were independently qualified against the archived publisher text. [Source panel](../nhc_issued_cutoff_reader_panel/README.md) · [Reader protocol](protocol.json)

Each count below requires both cutoffs and both document orders after pooling the two mirrored answer layouts. A tie fails. The primary result is strict joint support and wind accuracy on changed cases. Stable wind and stable support are scored separately.

| Frozen reader | Changed wind / support / joint (27 cases) | Stable wind / support / joint (27 cases) |
| --- | --- | --- |
| Untouched Llama 3 8B | 0 / 0 / 0 | 27 / 0 / 0 |
| Matched KAM, three paired seeds | 0 / 0 / 0 each | 26–27 / 0 / 0 each |
| Matched dot, three paired seeds | 0 / 0 / 0 each | 27 / 0 / 0 each |
| Untouched SmolLM3 3B | 0 / 0 / 0 | 22 / 0 / 0 |
| Exact typed lookup | 27 / 27 / 27 | 27 / 27 / 27 |
| Earliest, latest, first shown, or last shown matching version | 0 / 0 / 0 each | 27 / 0 / 0 each |

The untouched-Llama 25% joint floor and the matched KAM-versus-dot gate both miss. The paired strict changed effect is zero in all three seeds, with a degenerate conditional interval on the fixed cases. Untouched Llama's pooled support correctness on changed cases is 14.81% before the new issuance and 83.33% after it, averaged across document orders. This describes the tested roster and prompt. [HPG aggregate](receipts/hpg/aggregate.json) · [Metal aggregate](receipts/metal/aggregate.json) · [Deterministic references](receipts/hpg/references.json)

The development split was used for integrity and template checks. No parameters, scoring thresholds or prompts were tuned. Both backends sealed all A/B scores before grading. All 96 generated projection logits matched the full-vocabulary canary bits, including 84 on HPG and 12 on Metal. HPG job **53709625** completed in **3:29** on one RTX PRO 6000 under the Joel Harley account. The experiments use frozen multiple-choice logit scoring. The results concern exact selection among shown historical versions, using the printed issuer clock. [Scheduler receipt](receipts/hpg/slurm-job-53709625.txt)

```sh
package=scripts/replay_inputs/nhc_frozen_reader_comparison
python3.11 -B "$package/verify_public.py"
python3.11 -B "$package/nhc_grade.py" --fixture
python3.11 -B "$package/nhc_references.py" --fixture --oracle scripts/replay_inputs/nhc_issued_cutoff_reader_panel/oracle.py
```

Authorized replay stages the private prepared panel and the exact earlier reader helpers and model pins in the trial lock, then follows `reader.sbatch` and the local runner's argument help. The deterministic reference scorer can rerun against either backend's score seal and source inputs without reading private model scores. [Trial lock](receipts/trial-lock.json)
