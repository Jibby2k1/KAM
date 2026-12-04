# Owner projection for the archived 2Wiki recurrence transfer

The frozen transfer protocol has SHA-256 `1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c`. Stage this exact protocol and the projector code in a new owner-only directory. The two public prior authorities are `scripts/replay_inputs/live_token_forward_geometry/2wiki-native-owner-execution.safe.json` and `scripts/replay_inputs/live_token_forward_geometry/2wiki-native-forward.safe.json`. The lexical cursor is `scripts/replay_inputs/hotpot_neighbor_recurrence/roster_projection.py` from the authenticated previous recurrence stage. Their SHA-256 values and the frozen originals are fixed in `project_twowiki_profiles.py`.

Use an allocated CPU and Python 3.11 or later with NumPy. The original scorer and source-handoff directories remain in place.

```bash
runtime="/blue/uf-dsi/$USER"
score_stage="$runtime/kam_twowiki_native_score_v1"
panels="$runtime/kam_twowiki_native_panel_seal_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -W error "$stage/fixture_project_twowiki_profiles.py" \
  --scored-source "$score_stage" --roster-code "$stage/roster_projection.py"
python -B "$stage/project_twowiki_profiles.py" \
  --scored "$score_stage" --handoff "$panels/run-1" "$panels/run-2" \
  --execution "$stage/2wiki-native-owner-execution.safe.json" \
  --calibration "$stage/2wiki-native-forward.safe.json" \
  --roster-code "$stage/roster_projection.py" \
  --protocol "$stage/PROTOCOL.md" \
  --protocol-sha256 1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c \
  --out "$stage/projection"
```

The projector authenticates the exact original scorer source manifest, old score protocols and fit authority, independent GPU execution receipt and all three original terminal receipts. The two original safe handoffs, token-wire bytes and owner-role sheet bytes must independently match before projection. The worker wire is walked lexically to recover anonymous case joins and native prompt widths without deserializing token values. The owner scan opens the indispensable correct-option bits to undo the intentional HMAC mirror shuffle and places the option-0 mirror first as in HotpotQA. It also reads the admitted component linkage and the gold and same-article null positions. Foil positions are skipped. The already-graded exact owner authority covers mirror payload equality for the original native inputs. The new projector rechecks legal positions and the two admitted masks' disjointness. Each NPZ envelope is hashed against the terminal receipt. Only `offsets.npy` and `scores.npy` are deserialized. The public score aggregate is scanned for its 48 original AUC calibration cells and source lineage, skipping the remaining metrics. The final projected mean rank reproduces every calibration cell within `8e-15` absolute tolerance.

The new directory contains `profile-projection.safe.json` and the owner-only `profiles.private.npz`. The latter holds `profiles` (`float64 [3,2,4,167,32]`) and `strata` (`uint8 [167]`, linked 0 and unlinked 1). Families are in the exact anonymous source handoff roster order. Axes are seeds `731201,731211,731221`, arms `top4-linear,top4-silu`, updates `64,128,192,256`, and coordinates `(correct option slot 0 then 1, layer 7/15/23/31, query head 0…3)`. No case ID, role mask, token value, orientation bit, score or answer array is stored. Preserve the 148 unlinked primary and 19 linked descriptive families in any subsequent grading. `project_twowiki_profiles.load_projection(directory, manifest_pin, protocol_sha256=...)` authenticates and returns `(profiles, strata)` for an independently gated owner-side grader. Keep the profile cube owner-side and transfer only aggregate results and the aggregate projection manifest.
