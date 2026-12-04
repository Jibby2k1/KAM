# Reproduce the temporal behavior forecast

The outcome is the late movement of an explicitly oriented mirrored answer margin. Earlier margins and evidence/null rank features use gold annotations. Test-set future targets remain sealed while computing those historical features and applying the two prediction functions. This is a cohort-conditioned analysis with earlier annotations available. Its prediction setup differs from a label-free inference policy. [Frozen comparison](PROSPECT.md)

Stage the source join and prediction code alongside their pinned protocol in a fresh mode-700 owner directory. Stage the exact authority files from the [join recipe](JOIN_RUNBOOK.md) under `authority/`. Include `owner_profiles.py` and `h0_geometry.py` from the [original geometry replay](../profile_component_stability/EXECUTION.md). The new stage reads the prior native arrays without modifying them. Keep all stage files and output blocks owner-only. SHA-256 the exact stage manifest before submitting. Both phases use the same stage and protocol commitments.

Run [the CPU batch](behavior.sbatch) from the staged directory under `uf-dsi` on `hpg-default`. Each phase checks the recorded terminal CPU jobs and the precise artifacts it needs. Development and held features run in parallel. The later phases take the completed predecessor job IDs and SHA-256 pins shown as uppercase arguments below. Append those IDs as Slurm `afterok` dependencies for each applicable phase.

```text
behavior.sbatch development STAGE_SHA
behavior.sbatch held-features STAGE_SHA
behavior.sbatch fit STAGE_SHA DEV_JOB DEV_FEATURE_SHA DEV_TARGET_SHA HELD_FEATURE_JOB HELD_FEATURE_SHA
behavior.sbatch held-targets STAGE_SHA HELD_FEATURE_JOB HELD_FEATURE_SHA FIT_JOB PREDICTION_LOCK_SHA
behavior.sbatch grade STAGE_SHA HELD_FEATURE_JOB HELD_FEATURE_SHA FIT_JOB PREDICTION_LOCK_SHA HELD_TARGET_JOB HELD_TARGET_SHA
```

The join preserves the original mirrored orders and fold assignments. The fitter rejects any fold count other than 69/69 and 74/74 for development and test, respectively. The held target worker authenticates both fitted coefficient matrices, the held predictions, stage manifest and the original held join before reading late targets. The grade independently repeats the fit-lock checks and emits `grade-JOB/profile-stability-behavior.safe.json`. Undefined relative errors are recorded for their affected endpoints or subgroups. Export only the aggregate and accounting receipts after the grade succeeds. [Join fixture](fixture_lead_join.py) · [Predictions and evaluation fixture](fixture_prediction.py)
