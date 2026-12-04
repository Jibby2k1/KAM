# Replay contract for the field projection amendment

Run in an isolated owner stage with the exact original `census_capacity.py`, `zip_metadata.py`, `SOURCE_LOCK.json` and `PROSPECT.md` together in a separate parent directory. The amended runner verifies the original code, prospect and lock before content access and also verifies its own `AMENDMENT.md`. The original `fixture_census_capacity.py` is needed only for the invented test.

```sh
PYTHONPATH="$census_original_stage" python -B fixture_census_projected_capacity.py
PYTHONPATH="$census_original_stage" python -B census_projected_capacity.py \
  --archive-dir "$census_original_archives" \
  --acquisition "$census_original_owner_receipt" \
  --acquisition-sha256 "$census_original_owner_receipt_sha256" \
  --output "$census_amended_new_aggregate"
```

Supply the exact original owner acquisition and a new aggregate path. The original implementation authenticates both archives before reading either body. It opens only the four previously approved members. The amended reader changes byte partitioning and accessed-field conversion. It retains the old record and population conditions and reconciles each emitted member row total against the original join count.

`projection_amendment.members_by_state` contains the two approved member roles for each state, with `publisher_rows` and `rows_with_invalid_utf8_in_excluded_fields`. These are aggregate row counters. A non-ASCII accessed field stops with a categorical message and no result sheet. No record location, bytes or individual count is written. No model role is issued.
