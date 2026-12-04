# Reproduce the donor-only geometry forecast

Use the exact published source projections and frozen protocol. Stage the code, its public dependencies and source authority metadata using the [copy map](AUTHORITY_RUNBOOK.md). Add `run_forecast.py`, `donor_forecast.py`, `coordinate_procrustes.py` from [the original alignment comparison](../profile_coordinate_alignment/coordinate_procrustes.py), and `forecast.sbatch`. Manifest every staged source file under `SOURCE.sha256` and retain its digest. Keep the stage directories and files owner-only.

Run these commands from the same authenticated stage under `uf-dsi` on `hpg-default`. Each phase requests a single CPU and uses separate owner release directories.

```text
forecast.sbatch forecast STAGE_SHA
forecast.sbatch grade STAGE_SHA FORECAST_JOB PREDICTIONS_SHA FORECAST_LOCK_SHA
```

Submit the second command after exact successful scheduler accounting for the first, using the two digests printed by the forecast job. The forecast processes the early recipient profile and the original donor planes. The grade independently verifies the forecast job, its SHA-256 lock, the profile ordering and which numeric recipient plane is permitted. Its safe aggregate is `grade-GRADE_JOB/donor-geometry-forecast.safe.json`. Keep both private forecast files and the source projections on the cluster. [Forecast and grading core](donor_forecast.py) · [Owner gates](profile_authority.py) · [Forecast fixture](fixture_donor_forecast.py) · [Owner fixture](fixture_profile_authority.py)
