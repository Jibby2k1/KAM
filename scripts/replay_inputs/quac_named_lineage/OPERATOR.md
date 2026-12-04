# Run the named-history QuAC census

The operator verifies the registered source and historical identity projections, then writes a count-only receipt and an owner-only reference to the retained original winners. It issues no reviewer materials or source roles. The inherited complete-prefix floor is 200 surviving components. The separate first-two counts show whether a future balanced 12+12 draw and an additional 24 untouched first-two components would be possible. These counts issue no draw and choose no reserve.

## Build and verify the public stage

Create a new canonical mode `0700` directory. Use clean copies of these public assets and code. The paths on the left are the names expected inside the stage. The paths on the right refer to the KAM checkout.

| Stage entries | Source |
| --- | --- |
| `PROTOCOL.md` | `scripts/replay_inputs/quac_named_lineage/PROTOCOL.md` at SHA-256 `f296fc6d8d5bbd6474bd97e256112f1070e0d48941a3d86a7214ee4616582ef0` |
| `ancestor-protocol.md`, `quac_prefix_preflight.py` | `scripts/replay_inputs/quac_complete_prefix/PROSPECT.md` and `quac_prefix_preflight.py` |
| `e515/` | The seven members of `scripts/replay_inputs/quac_span_capacity/E515_SOURCE.tar.gz`, including `SHA256SUMS` |
| `e518/` | The seven members of `scripts/replay_inputs/quac_common_history/E518_SOURCE.tar.gz`, including `E518_STAGE.sha256` |
| `receipts/e515-capture.safe.json`, `receipts/e515-capacity.safe.json` | `scripts/replay_inputs/quac_span_capacity/receipts/capture.safe.json` and `capacity.safe.json` |
| `receipts/e518-common-history.safe.json` | `scripts/replay_inputs/quac_common_history/receipts/common-history.safe.json` |
| `receipts/repeat.safe.json`, `receipts/complete-prefix.safe.json` | Corresponding receipts in `scripts/replay_inputs/quac_complete_prefix/` |
| `receipts/nq-24.safe.json`, `receipts/maven-history.safe.json` | `scripts/replay_inputs/nq_source_span_confirm/source-capacity-twenty-four.safe.json` and `scripts/replay_inputs/maven_clause_binding/history-coverage.safe.json` |
| `nq-manifests/` | Only the 13 `nq-*-manifest.json` files enumerated by `nq_publisher_train_source/history_inventory.py`, from `results/general_benchmarks_evidence_loss/` |
| `history_inventory.py`, `source_components.py`, `run_source_census.py`, `fresh_nq_geometry.py`, `train_annotation.py`, `census_maven.py` | Flatten the five NQ files from `scripts/replay_inputs/nq_publisher_train_source/` and the MAVEN file from `scripts/replay_inputs/maven_clause_binding/` |
| `lineage.sbatch`, `run_quac_lineage.py`, `quac_lineage.py` | This implementation |

Create a checksum manifest from those exact stage files. Verify its SHA-256 independently, outside the job. `STAGE_MEMBERS` in the operator gives the full allowlist. Use ordinary two-space `sha256sum` lines and no header. Place scheduler logs in the separate owner output directory.

```sh
(
  cd "$quac_lineage_stage"
  LC_ALL=C find . -type f ! -name SOURCE.sha256 -print | sed 's|^\./||' | LC_ALL=C sort |
    xargs sha256sum > SOURCE.sha256
)
quac_prospect_sha=f296fc6d8d5bbd6474bd97e256112f1070e0d48941a3d86a7214ee4616582ef0
python3.11 -I -B -W error "$quac_lineage_stage/run_quac_lineage.py" \
  --stage "$quac_lineage_stage" --stage-sha256 "$quac_stage_sha" \
  --protocol-sha256 "$quac_prospect_sha" --verify-only
```

The dry verification checks file hashes, both nested source stage manifests, the original QuAC aggregate phase authority, the NQ and MAVEN safe receipt schemas, and the exact NQ metadata replay. It accepts none of the private input path arguments and writes no output. The public safe receipts authenticate original programs and history counts. They cannot reconstruct retained winners, private passage banks, or reviewer eligibility from aggregates alone.

## Owner execution

The full CPU invocation uses three existing owner-local files. Supply their canonical absolute paths and keep each in an owner-held mode `0700` immediate directory with mode `0600` on the file. The QuAC cache is the exact `val.private.json` mirror of the author validation source. The other two files are the original NQ `extra-history.private.json` and MAVEN `known-kam-history.private.json` committed by the safe receipts. The stage performs no network or cross-environment transfer. Use the owner’s existing exact cache or recover the unchanged publisher object through its separately registered acquisition procedure. This wrapper accesses no model or newer NQ role files.

```sh
(
  umask 077
  cd "$quac_lineage_stage"
  sbatch --output="$quac_owner_output/slurm-%j.out" lineage.sbatch \
    "$quac_stage_sha" "$quac_prospect_sha" "$quac_validation_cache" \
    "$quac_nq_typed_history" "$quac_maven_history" "$quac_owner_output"
)
```

The worker requires `hpg-default`, the `uf-dsi` account and no GPU. It checks the stage and public ancestors before accepting owner inputs. It restores the frozen repeat stop, repeats all six E515 and four E518 cases, verifies the complete-prefix tally exactly, then projects the same winning source coordinates while screening all 1,000 sections. Compare the Slurm completion and printed SHA-256 of `lineage.safe.json` independently. Both output files are under `lineage-JOB`, published together in a new protected directory. Use a different output job directory for independent replay. Scientific counts and source references must agree, while scheduler IDs and linked receipt digests may vary.

## Exact result schema

`lineage.safe.json` has these top-level fields. `lineage` contains source SHA-256 and size, author role, exact Stage and protocol pins, the old repeat and complete-prefix receipt pins, E515 and E518 metadata and code-stage pins, and both NQ/MAVEN safe and private-history pins. The public `retained_private_sha256` binds the owner references.

| Field | Contents |
| --- | --- |
| `study`, `job_id` | `kam-quac-named-lineage-census-v1` and Slurm job number as a string |
| `lineage`, `coverage` | Commitments and public aggregate coverage, including explicitly unavailable roles |
| `counts` | Original 1,000-section and 721-group counts, original selected tiers, hit counts by typed cause and named history, direct and closure-only component exclusions, and title/body-only sensitivity |
| `first_two_capacity` | `original_adjacent_first_two_by_legacy_stratum`, `retained_adjacent_first_two_by_legacy_stratum`, `would_allow_12_per_stratum`, `counts_after_hypothetical_12_per_stratum`, `would_leave_24_more_untouched`, `reviewer_or_reserve_roster_selected` |
| `retained_components`, `decision`, `source_floor` | Actual retained count, `retained-source-floor-met` or `retained-source-floor-missed`, and fixed floor `200` |
| `selected_representatives_preserved`, `reviewer_material_issued`, `new_nq_roles_opened`, `model_or_outcome_accessed`, `native_quac_test_opened` | Preservation is true, all four access or issuance flags are false |
| `retained_private_sha256` | SHA-256 of exact owner reference bytes |

The nested first-two stratum keys are `strong` and `complement`. The count includes only unchanged adjacent winners with exact native turn indices `[0, 1]`. The original strong check uses the inherited old 12-whitespace-token geometry. The reserve diagnostic is `null` if the initial hypothetical draw is unavailable. It describes source capacity, before any semantic review, tokenizer or reader check.

`retained.private.json` contains exactly `study: kam-quac-named-lineage-retained-v1`, `lineage`, `counts_sha256`, `partition_sha256`, and `rows`. Each row contains only `group`, `component`, `section`, `turns`, `tier`, `legacy_geometry`, and `priority_sha256`. `group` is the E515 representative ordinal and `section` the unchanged winning physical section ordinal. `turns` identifies both native target positions. The component commitment binds the source and the full inherited list of section ordinals. It stays owner-side. `counts_sha256` commits to the canonical safe JSON before `retained_private_sha256` is added. `partition_sha256` commits to the ordered list of inherited group representatives over all physical source sections. Canonical serialization is sorted compact ASCII JSON with a trailing newline. No row includes author turn IDs, spans, text, reviewer material, answer labels or role assignments. A later owner-only admission adapter can reconstruct exact winners from the same immutable source and compare retained references. It must authenticate both output files before assigning any roles independently.

Both generated fixtures run against invented data. The dry public stage check has also been independently replayed without the three owner inputs.

```sh
quac_replays="$quac_repo/scripts/replay_inputs"
export PYTHONPATH="$quac_replays/nq_publisher_train_source:$quac_replays/maven_clause_binding"
python3.11 -B -W error "$quac_replays/quac_named_lineage/fixture_quac_lineage.py" "$quac_repo"
python3.11 -B -W error "$quac_replays/quac_named_lineage/fixture_quac_lineage_operator.py" "$quac_repo"
```
