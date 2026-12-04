# Owner-side temporal lead data join

This stage prepares two independently issuable owner capsules using the frozen temporal lead protocol SHA-256 `47178925125d7128fe29da303469ec3634e1fa4090ab91cdd4228c913206decc`. Request CPU only. The existing native tensors and prior projections remain in their original directories. Each phase writes a new mode-600 NPZ in a separate owner-only stage and prints its SHA-256 on standard output.

## Stage files

Use `issue_lead_block.py`, `lead_join.py` and `archive_authority.py` from here. Include the exact existing `owner_profiles.py` and `h0_geometry.py` from `scripts/replay_inputs/profile_component_stability/` on the authenticated import path. Provide the independently published protocol Markdown and public authority files:

| Authority name | Published path under `scripts/replay_inputs/` |
| --- | --- |
| `metric_strain.py` | `hotpot_neighbor_recurrence/metric_strain/metric_strain.py` |
| `grade_metric_strain.py` | `hotpot_neighbor_recurrence/metric_strain/grade_metric_strain.py` |
| `hotpot-recurrence.safe.json` | `hotpot_neighbor_recurrence/recurrence.safe.json` |
| `hotpot-strain.safe.json` | `hotpot_neighbor_recurrence/metric_strain/metric-strain.safe.json` |
| `twowiki-strain.safe.json` | `twowiki_neighbor_replication/metric_strain/metric-strain.safe.json` |

Bind the prior Hotpot null calibration metadata (`development-null-calibration.safe.json`, `d6c2d25fea737ffd6cca11e252094cda2f18962e43e78652741e279b43deb4a9`) and 2Wiki execution metadata (`2wiki-native-owner-execution.safe.json`, `d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d`) from the public `live_token_forward_geometry` package. Their specific CLI arguments below can refer to newly staged copies with exact bytes.

## HotpotQA inputs

With `owner=/blue/uf-dsi/$USER` and `base=/blue/bala1s/$USER`, preserve the archived 138 development families. The old archived inputs path on Bala is an authority-file read. The job itself can use a project CPU allocation.

```sh
python -B -W error issue_lead_block.py --source hotpot --phase features \
  --projection "$owner/kam_hotpot_neighbor_recurrence_v1/projection-54144643" \
  --native-tapes "$owner/kam_hotpot_forward_native_development_v1" \
  --hotpot-inputs "$base/kam_live_token_factorial_nov28_v1/inputs.json" \
  --hotpot-canary "$owner/kam_hotpot_forward_native_canary_v1/forward-geometry-canary-731201.safe.json" \
  --hotpot-fit-authority "$owner/kam_nq_upstream_native_v1/fit-authority.json" \
  --hotpot-span-replicas "$owner/kam_hotpot_forward_development_spans_v1/run-1/development-spans" "$owner/kam_hotpot_forward_development_spans_v1/run-2/development-spans" \
  --hotpot-null-replicas "$owner/kam_hotpot_forward_development_null_v1/run-1/development-null" "$owner/kam_hotpot_forward_development_null_v1/run-2/development-null" \
  --hotpot-null-calibration "$PUBLIC_HOTPOT_CALIBRATION" \
  --authority "$AUTHORITY" --protocol "$PROTOCOL_PATH" --protocol-sha256 "$PROTOCOL_SHA256" --out "$OWNER_OUTPUT"
```

For development targets use `--phase targets --feature-block HOTPOT_FEATURE_NPZ HOTPOT_FEATURE_SHA256` and a new output path.

## 2Wiki inputs

```sh
python -B -W error issue_lead_block.py --source twowiki --phase features \
  --projection "$owner/kam_twowiki_neighbor_replication_v1/projection-54146615" \
  --native-tapes "$owner/kam_twowiki_native_score_v1" \
  --twowiki-handoff-replicas "$owner/kam_twowiki_native_panel_seal_v1/run-1" "$owner/kam_twowiki_native_panel_seal_v1/run-2" \
  --twowiki-execution "$PUBLIC_TWOWIKI_EXECUTION" \
  --authority "$AUTHORITY" --protocol "$PROTOCOL_PATH" --protocol-sha256 "$PROTOCOL_SHA256" --out "$OWNER_OUTPUT"
```

Only after the independently successful prediction-lock job, use `--phase targets --feature-block TWOWIKI_FEATURE_NPZ TWOWIKI_FEATURE_SHA256 --prediction-lock LOCK_JSON LOCK_SHA256 --frozen-prediction PREDICTION_NPZ --stage-manifest-sha256 STAGE_SHA256 --fitted-model FITTED_MODEL_NPZ` and a new output. Use the independently verified stage manifest SHA-256 from the successful prediction lock. The assembler checks the exact features, family order, folds, lock schema and outcome barrier. It verifies the frozen predictions and fitted model bytes before reading any target member. The model uses binary64 mean and scale vectors of shape `(13,)`, base coefficients of shape `(18,4)`, and augmented coefficients of shape `(19,4)`. All words must be finite. Zero feature scales are allowed. The scheduler launcher also verifies successful prior job accounting.

## Output and audit scope

Feature construction checks the exact early pair of old cross-fit strain summaries. It replays every selected early AUC coordinate against the pinned profile projection and skips update 256 in the profile payload. It reads only offsets/scores at age 64 and the registered physical top-four indices and option logits at ages 128/192. Feature issuance has no valid age-256 state request. The separate target role authenticates age 192/256 only. All physical target hit counts preserve both mirrors and all four-by-four sites.

The NPZ keys are `values` (binary64 with axes fit, arm, family, column), `folds` (uint8 family axis with labels 0 and 1), and `alignment_sha256` (scalar Unicode string). No family IDs, token words, raw logits, or score vectors are written into the new blocks. Export no paired rows or source arrays. The later grade emits public aggregate results.

The local Python fixture `fixture_lead_join.py` generates all its inputs, including owner NPZs and the holdout lock. It checks mirrored margin sign and exact hit differences, old fold normalization, early-only reading with all future paths absent during feature construction, and rejection before target tapes open when the stage pin differs, the held prediction lock fails, or the fitted model digest, array inventory or coefficient values fail verification.
