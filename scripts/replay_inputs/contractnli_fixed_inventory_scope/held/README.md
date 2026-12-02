# ContractNLI exact held source stage

The [frozen prospect](PROSPECTIVE.md) pins the actual independently admitted V3 dev envelope and its exact parent projection digests. The precomputed [locked plan](held-locked-plan.safe.json) was reproduced using the exact retained training-era ZIP footer and the previous offline projection helper. It gives only the one authorized prospective native member. No test-body content is used by the stage fixture.

    ./check.sh python3.11

The checks reauthenticate the V3 safe envelope, replay generated source and custody fixtures, and verify 17 principal functions against their prior exact fingerprints. An optional footer argument recreates the locked offset metadata using only the previously authenticated local footer.

    ./check.sh python3.11 "$FOOTER"

## Owner-only path under separately authorized scope

Use the existing independently verified V3 dev output directory and verifier. Set `V3_VERIFY_SHA` to the frozen `9171d8d24c133f506c3ab265bfe03f3326df3f7d310d4a62b0109bdf418272f1`. The tool checks the safe receipts and both exact private attachments before generating the same locked plan. Under separately authorized scope the held one-member response may then be supplied to offline extract. The response JSON has the same exact status, resolved URL, ETag, Content-Range, Content-Length, body digest, and normalized identity encoding fields as the prior development capture. The helper does not initiate any network transport.

    python3.11 -B offline_member.py plan test --footer "$FOOTER" --output "$TEST_RANGE_PLAN" \
        --dev-directory "$DEV_V3_OUTPUT" --dev-verifier "$V3_VERIFIER" --dev-verifier-sha256 "$V3_VERIFY_SHA"

    python3.11 -B offline_member.py extract test --footer "$FOOTER" --range-file "$TEST_RANGE_BODY" \
        --response-receipt "$TEST_RESPONSE" --response-receipt-sha256 "$TEST_RESPONSE_SHA" \
        --output "$TEST_JSON" --member-receipt "$TEST_MEMBER_RECEIPT" \
        --dev-directory "$DEV_V3_OUTPUT" --dev-verifier "$V3_VERIFIER" --dev-verifier-sha256 "$V3_VERIFY_SHA"

Project the unchanged publisher 123-document held member with the same exact V1 owner attestation/nonce and previous train, dev, and V2 bridge used by V3. The SHA flags are commitments to the corresponding receipt or attestation bytes.

    python3.11 -B projector.py project test --train "$TRAIN_JSON" --dev "$DEV_JSON" \
        --dev-receipt "$DEV_V2_BRIDGE" --dev-receipt-sha256 "$DEV_V2_BRIDGE_SHA" \
        --test "$TEST_JSON" --test-receipt "$TEST_MEMBER_RECEIPT" --test-receipt-sha256 "$TEST_MEMBER_SHA" \
        --attestation "$PRIOR_SCOPE" --attestation-sha256 "$PRIOR_SCOPE_SHA" --nonce "$OWNER_NONCE" \
        --dev-directory "$DEV_V3_OUTPUT" --dev-verifier "$V3_VERIFIER" --dev-verifier-sha256 "$V3_VERIFY_SHA" \
        --output "$TEST_OUTPUT"

To rederive via independent graph traversal, substitute `verify test` with the same inputs, `--compare "$TEST_OUTPUT"` and a fresh verifier file path as `--output`. A source stop for annotated whitespace writes a count-only receipt and creates no key or carrier. A source read does not open any model output or modify any previously held file. [Prospective encoder canaries](ENCODER_FOLLOWUP.md)
