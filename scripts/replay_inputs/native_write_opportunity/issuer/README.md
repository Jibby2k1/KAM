# Owner-only 2Wiki opportunity capsule issuer

This issuer projects the already sealed 2Wiki handoff under prospective protocol f3c21ccd9c6b0a47253917f28826cc1237e50c1df326c4d5d004b14eff062a06. It opens the archived handoff, blind and owner files in place. It never opens the publisher rows, any per-case score tape, or any prior result. The official preflight and selection receipts establish the old corpus, issued-window and original component exclusions. The two archive replicas are physically separate and must have exact committed bytes. The original archive validator checks all 167 families, both orderings and all three masks. This issuer also confirms the terminal Choice marker and checks each mask lies entirely in its registered candidate article before that marker.

The archive already chose the ordering of the two presentations by a private keyed digest. Preserve those two arrays in exactly their archived order. Each new ID is the lowercase hex HMAC-SHA256 under a newly generated 32-byte secret, over the ASCII domain kam-2wiki-native-write-opportunity:family:v1: followed by the exact original owner's lowercase hex family ID. The worker rows are sorted by these new IDs. The wire contains exactly 148 unlinked families, with evidence and same-article position lists. Option correctness, archive IDs, family labels, the linked lane, and foil position lists remain with the original owner. The supplied evidence positions can reveal which article is designated evidence. The worker envelope carries no provided gold option field.

Use a new owner stage of mode 0700, a new mode-0600 key, and a nonexistent output directory directly below an owner-only parent. Create the HMAC key exactly once and keep it separate from both outputs. Run the fixture against the pinned original code before the production issuer. The fixture constructs invented archived prompts, orientations and source witnesses. It does not open any archived case.

    umask 077
    python3.11 -B fixture_issuer.py \
      --old-contract "$old_scored_stage/native_contract.py" \
      --old-validator "$old_scored_stage/reduce_native_forward.py"

    python3.11 - "$owner_secret" <<'PY'
    import os
    from pathlib import Path
    import sys
    with Path(sys.argv[1]).open("xb") as out:
        out.write(os.urandom(32))
    PY

    python3.11 -B issue_capsule.py \
      --protocol "$registered_prospect" --panel "$archived_panel_1" --replica "$archived_panel_2" \
      --source-preflight "$approved_original_source_preflight" --selection-lock "$approved_original_selection_lock" \
      --old-contract "$old_scored_stage/native_contract.py" \
      --old-validator "$old_scored_stage/reduce_native_forward.py" \
      --key "$owner_secret" --out "$never_issued_owner_capsule"

Supply only the owner-local opportunity-wire.private.json and the independently recorded SHA-256 to the registered worker. The issuance.safe.json accompanies the wire as counts and source provenance. The wire is written first and the safe complete issuance receipt last. A repeated invocation does not overwrite either output. The archive, case data and keys must remain in their original HPG custody. This scratch package issues no live capsule.
