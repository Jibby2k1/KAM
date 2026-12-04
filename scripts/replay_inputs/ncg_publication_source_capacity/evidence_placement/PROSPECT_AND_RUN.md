# NCG documented evidence placement

The organizer’s ExperimentalSetup example shows a **from sentence** member next to nested object branches in a predicate value. The field can describe a descendant edge. That documented placement justifies a limited new syntax interpretation. The earlier source receipt still fails its original syntax gate. The diagnostic finding that 63 of the 69 coordinate-valid dictionary-stop papers show only the known evidence-field shape does not predict how many files or evidence attachments satisfy this add-on. [Organizer annotation example 4](https://ncg-task.github.io/data.html)

## Exact structural rule

Interpret a predicate’s object map as the documented placement only when it contains the literal **from sentence** field with a string value and at least one ordinary object entry. Every ordinary entry must itself contain a nested object. Keep that field’s exact JSON path and the full paths to each ordinary graph edge. Preserve object and array indices separately, including the string and child-object positions in the legacy array-pair representation. Keep the original graph and flat bytes. Disallow duplicate keys, malformed syntax, unsupported scalar/list object-map values, or a metadata-only object map with no branches. An escaped multiline evidence string can parse as an original string, and it remains unavailable as a single-line witness. A literal control character that made JSON invalid stays invalid. Legacy-valid graphs must reproduce the original ordered triples exactly and cannot acquire a new evidence field.

The new field describes the branch of its containing object map. It may apply to an immediate or deeper edge only when that candidate resolves uniquely within the branch. Check all paths for a complete literal subject, predicate and object token footprint in the exact unique marked Stanza line. Check that the three locations can be distinct and nonoverlapping. Two compatible paths are ambiguous, even with the same labels, or when a competitor lacks a flat counterpart or marked phrase annotation. The add-on neither assigns the witness to every descendant nor chooses the first superficially matching branch.

An exact placement additionally requires agreement between the whole graph and flat label sets, exactly one matching flat statement occurrence, and one distinct publisher phrase span per role in that same marked line. Treat a conflicting local legacy evidence field as unavailable. If different new fields assign an edge to distinct physical spans, or if two graph paths compete for the same physical spans, neither assignment qualifies. Identical independently located evidence fields can describe the same placement. Retain each attachment provenance in memory and count distinct edge placements separately. Missing source coordinates, repeated physical lines, ambiguous spans, disagreement and unsupported attachment scope yield unavailable status.

For a structurally exact placement, in-memory provenance contains the raw JSON path to the evidence field and branch, the graph edge’s subject/predicate/object paths, the original flat statement ordinal, the original source sentence ordinal and exact token and byte intervals. The worker releases aggregate counts only. This verification establishes a witnessed syntactic placement under exact matching. It does not estimate relation capacity, approve an evidence intervention, or qualify paper-level source disjointness. No paper histories, rights inference, selection, reader, or model enters the add-on. Any future role would still require independent crosswalks and admitted history plus the original typed singleton and three-payload requirements.

## Owner execution

Use the parent NCG stage and original grammar-diagnostic directory on **PYTHONPATH**. The fixture reads only invented examples and the published safe authority. The owner command reauthenticates every source file and replays both exact earlier aggregates before interpreting the documented form.

    PYTHONPATH="$NCG_STAGE:$GRAMMAR_STAGE" python3 -B fixture_placement.py

    PYTHONPATH="$NCG_STAGE:$GRAMMAR_STAGE" python3 -B reconcile_placement.py \
      --metadata "$NCG_STAGE" --protocol "$PROSPECT" --protocol-sha256 "$PROSPECT_SHA" \
      --lock-sha256 "$LOCK_SHA" --rights "$RIGHTS" --rights-sha256 "$RIGHTS_SHA" \
      --owner-root "$OWNER_SNAPSHOT" --snapshot-sha256 "$SNAPSHOT_SHA" \
      --prior-safe "$PRIOR_SAFE" --prior-safe-sha256 "$PRIOR_SAFE_SHA" \
      --prior-grammar-safe "$PRIOR_GRAMMAR_SAFE" --prior-grammar-safe-sha256 "$PRIOR_GRAMMAR_SAFE_SHA"

The previously registered owner authorities remain the same as in the [grammar diagnostic runbook](../grammar_diagnostic/README.md). The additional safe input is **grammar-54242528.safe.json**, SHA-256 **bf51d1368a04a598842da412d8922782e95d89090fbf3ae6079e318177789b30**. It binds the exact original diagnostic code, SHA-256 **43a74833a4b168fbc0065dd9f72fb61ece5b7705a952c4c8e52b3fbd40e03185**.

One safe JSON object is written to stdout. It separates the original syntax replay, the structure recognized by the add-on, graph/flat agreement, and exact or unavailable evidence placements. Features report occurrences, distinct paired units, and distinct papers. Slices preserve all original paper records and separately describe coordinate-valid and coordinate-excluded papers. These categories leave the original syntax pass count and capacity decision unchanged.
