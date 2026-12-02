# E260 aggregate-only cluster audit handoff

This stage has no model implementation or private data. It verifies the 67 inherited safe source files through the E255 manifest and transitive E248/E236/E209/E191 seals. Exact previously registered E255 and E248 aggregate SHAs and three E248 terminal pins are embedded. It reuses E255's original in-custody authority and score decoding against the E209 custody role from the frozen lock. E255's prerelease and final per-checkpoint semantic grade and E209's original seven-model published score summary must independently replay. The E209 original publisher-ID selection is reconstructed from the authenticated scorer role using its original balance salt and compared to the archived directions. E248's original opaque SHA assignment is independently verified against the actual authenticated fixed-cardinality layout census. Only after these gates does E260 evaluate the exact conditional assignment laws. All raw data stay on HPG storage and no new inference or training job is needed. If any check fails, the program reports the exception type and an aggregate stop with no protected row content.

```sh
shasum -a 256 -c E260_STAGE.sha256
python3.11 -B fixture_e260.py | diff - generated-fixture.json
sbatch "$stage/e260_audit.sbatch" "$stage" "$owner_only_output" "$E260_STAGE_SHA" \
  --e255-stage "$exact_prior_e255_stage" \
  --e255-aggregate "$prior_e255_53766952_aggregate" \
  --e248-aggregate "$prior_e248_53766844_aggregate" \
  --terminal "$untouched_53764820_terminal" \
  --terminal "$kam_731201_53764820_terminal" \
  --terminal "$dot_731201_53764820_terminal"
```

Use absolute paths and terminal order untouched, fixed-seed KAM, fixed-seed dot. The E248 CPU summary authenticates each terminal independently. An authorized alternate calibration-run directory is accepted only inside the pre-registered E209 custody and with the original exact terminal and score pins, just as E255. The previous E255 job's already authenticated CPU aggregate path is `/blue/uf-dsi/rvalle1/kam_e255_gap_fixed_cardinality_grade_20261202_v1/grade-v1/run-53766952/aggregate.json`. This job asks for 1 UF DSI CPU, 8 GiB and five minutes. It uses no GPUs or Bala compute. Allow ordinary accounting and inspection of solely `aggregate-$SLURM_JOB_ID.json` once completed. The stage does not write user or scorer payloads. The temporary reproduced prior admission contains only the same aggregate commitments and is removed before final output.

Success counts use exact integer combinatorics. The discrete quantile is the smallest attained success count whose cumulative probability reaches the requested percentile. Strict point equivalence probability compares accuracy points with the fixed pooled value. It has a different target from the original paired title-bootstrap equivalence. Aggregated forward/mirror hit class counts suffice to rederive every single-arm exact law. The optional fixed scalar across three arms uses the shared per-case orientation variance and emits only overall moments. Generated tests confirmed the entire small-support sample space, both independent and exactly fixed quotas including extreme counts, tie abstention, strict band equality and shared-arm covariance.
