# Donor-only geometry forecast custody

Use the exact registered `PROSPECT.md` with SHA-256 `8202933d7b2d31e6f2e4e9409d1459cdce2147f8fa43ac08185538d796fe1f4c`. This is a geometry-only replay using the original annotation-conditioned AUC profiles. Both phases use separate one-core CPU jobs and write only owner-local inputs and artifacts before the final aggregate grade.

## Source paths and role order

| Role | Owner projection path | Pinned safe receipt |
| --- | --- | --- |
| HotpotQA donor | `/blue/uf-dsi/$USER/kam_hotpot_neighbor_recurrence_v1/projection-54144643` | `3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31` |
| 2Wiki recipient | `/blue/uf-dsi/$USER/kam_twowiki_neighbor_replication_v1/projection-54146615` | `05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea` |

Use `profile_authority.py` and the forecasting executor in a new mode-700 stage. Include the following public code and authority labels in `SOURCE.sha256`. Paths in the second column are relative to `scripts/replay_inputs/` of the public project.

| Verified stage name | Published source |
| --- | --- |
| `owner_profiles.py` | `profile_component_stability/owner_profiles.py` |
| `archive_authority.py` | `profile_stability_behavior/archive_authority.py` |
| `lead_join.py` | `profile_stability_behavior/lead_join.py` |
| `authority/metric_strain.py` | `hotpot_neighbor_recurrence/metric_strain/metric_strain.py` |
| `authority/grade_metric_strain.py` | `hotpot_neighbor_recurrence/metric_strain/grade_metric_strain.py` |
| `authority/hotpot-strain.md` | `hotpot_neighbor_recurrence/metric_strain/PROSPECT.md` |
| `authority/hotpot-strain.safe.json` | `hotpot_neighbor_recurrence/metric_strain/metric-strain.safe.json` |
| `authority/hotpot-recurrence.safe.json` | `hotpot_neighbor_recurrence/recurrence.safe.json` |
| `authority/twowiki-strain.safe.json` | `twowiki_neighbor_replication/metric_strain/metric-strain.safe.json` |

Include the exact protocol, stage launcher, model, and all imports in the same manifest. The stage launcher independently verifies the externally supplied manifest and every recorded digest prior to module imports. The additional authority check is `python -B profile_authority.py --stage DIR --stage-manifest-sha256 SHA --protocol-sha256 SHA`. The final fit and grade caller should execute `verify_stage` and use the returned `Stage` in each phase.

## Phase API and output

- `prepare_forecast_inputs(stage, hotpot_projection, twowiki_projection)` opens the complete Hotpot projection through the old H0 loader, independently reproduces its old aggregate, and provides `donor` shape `[3,2,2,138,32]` at updates 192 and 256, plus `donor_strata` and `donor_folds`. It returns only the recipient's update-192 numeric plane of shape `[3,2,148,32]`, its original 74/74 folds and an opaque family-order commitment.
- `seal_predictions(stage, inputs, forecasts, technical, job_id=..., output=..., lock_output=...)` writes a private NPZ with a single `predictions` array, shape `[3,2,5,148,32]`, and a same-directory lock JSON. Write in a separate owner run directory. Record both file SHA-256 outputs and the actual prediction job ID. The five methods follow the frozen order identity, full, chord_quarter, polar_quarter and scrambled_matched. Explicit unresolved cells retain the full shape and use all-NaN method planes, preserving denominators.
- Gather the exact successful prediction CPU accounting row with `sacct -X -n -P -j "$PREDICT_JOB" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES`, and save one matching line under a new owner-private filename. The grade caller verifies the accounting snapshot SHA-256 in addition to the new lock and prediction SHA-256 values. Pass the real separate grade job ID.
- `prepare_grade_inputs(stage, twowiki_projection, predictions=..., predictions_sha256=..., forecast_lock=..., forecast_lock_sha256=..., prediction_job=..., grade_job=..., prediction_accounting=..., prediction_accounting_sha256=...)` authenticates all three witnesses before decoding the numeric update-256 2Wiki plane. It validates the original full projected archive digest and matches its opaque recipient alignment to the forecast lock before decoding. It returns `predictions`, `recipient_256`, `recipient_folds` and `technical` in memory for grading. Original model answer logits and publisher records are outside these inputs.

The early reader computes the sealed NPZ file hash as an opaque byte stream, then seeks to update 192 and decodes its binary64 values only. If separate physical possession of early and late bytes becomes a protocol requirement, use a distinct owner projection process to make signed per-age members before staging the early file. The existing full 2Wiki H0 loader decodes all ages and belongs outside the forecast caller.

The generated fixture poisons all nonissued numeric planes, verifies original unlinked ordering and 74/74 folds, and checks prior-job identity, failed/non-CPU accounting, changed pins, downstream row/fold mismatch, and explicit unresolved forecast lanes. No underlying owner source was opened to prepare these helpers.
