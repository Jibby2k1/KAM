# Private NOAA development source handoff

The offline verifier admitted all 18 official western 2025 response packets
with their original hashes and reproduced all source counts and capacity
fields. The 14 native checkerboards and 14 independently selected natural
fillers define 112 individual query views. Reversing the order of the decoded
station histories and days reproduced the same selected contexts. The
materializer pins that assignment hash for any later release.
[Aggregate verification receipt](development_materialization_verification.safe.json) ·
[Western source qualification](DEVELOPMENT_RESULTS.md)

```sh
python3 -B fixture_materialization.py
python3 -B materialize_development.py \
  --metadata-packets "$KAM_NOAA_METADATA_DIR" \
  --value-responses "$KAM_NOAA_VALUE_DIR" --verify-only
```

Both input directories are owner-only. The metadata directory holds the
previously sealed publisher catalog and registry packets. The values
directory holds exactly `value-01.csv` through `value-18.csv` in the
locked batch order, with owner-only file permissions. A changed or missing
publisher response stops admission before any source handoff can be written.
Verification created only the aggregate receipt.

A separately authorized release uses an owner-only 32-byte binary alias key
and a new directory under an owner-only parent. The worker files contain
four normalized native observations per context and a separate opaque request
for each individual scope. Observation scopes are zero-based station and
date slots. The station and date slot permutations are independently keyed.
A renderer may translate each observation to
`Observation(scope=(station_slot, date_slot), amount_tenths=value)`.
The worker handoff omits source identifiers, cohort roles and grader fields.
The owner directory holds the facility/date crosswalk and the observed-world
answer and evidence keys. Only the worker subtree is intended for a worker.
The owner completion manifest authenticates all released files.

The handoff covers the four base observations. Additional natural
distractors, shams, render equivalence and model competence belong to the
registered reader study. [Generated rendered-context fixture](context_fixture.md) ·
[Reader development prospect](READER_DEVELOPMENT.md)
