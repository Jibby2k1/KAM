# E672 v4 exact relative table-file locators

The frozen v2 table-only concordance and v3 file-link stop remain in place. V4 pins the author’s exact `tables/<manifest basename>` convention and the exact seven-column header, then replays the exact v2 concordance, then removes one publisher CSV envelope around each of 1,646 annotation records. Exactly 1,644 inner records must parse strictly. The two malformed records supply no questions, coordinates or answer values to qualification. Independent file-boundary and publisher ID linkage checks must agree before either malformed record can be routed. The complete project component of each linked malformed government record is excluded. The fit/tune/assessment graph and gates retain their original interpretation for the observable source.

## Reproduce the generated checks

Use Python 3.11+, the verified owner-local Java 17 binary and both official Maven Central jars pinned by the v2 lock.

```sh
export e672_java='/private/tmp/kam-dec03/e672-jdk17-temurin/jdk-17.0.21.1+2/Contents/Home/bin/java'
export e672_jars='/private/tmp/kam-dec03/german_table_roles_e672'
shasum -a 256 -c E672_STAGE.sha256
python3.11 -B audit_metadata_e672.py
python3.11 -B fixture_e672_v4.py --java "$e672_java" --jars "$e672_jars"
```

The generated replay exercises quoted commas and line breaks, rejection of a different header and bare locators, malformed-link failures, refusal of an altered v2 receipt, exact real-JVM table replay and all v4 source scopes. It includes two dropped government components and one unopened bank table.

## Owner-local run

The ZIP and v2 concordance JSON are already in owner custody. The v4 source lock pins both exact bytes. Use an absent safe output path. `framing-only` reports framing and loss counts before interpreting coordinate or value semantics. This first check is optional. Commissioning replays the same framing and v2 concordance before applying the inherited fit-only qualification.

```sh
export e672_archive='/private/tmp/kam-dec03/german-table-owner-e672-v1/german-table-source.private.zip'
export e672_v2_receipt='/private/tmp/kam-dec03/german-table-owner-e672-v1/concordance.v2.safe.json'
shasum -a 256 E672_STAGE.sha256
python3.11 -B census_e672_v4.py --stage-sha256 STAGE_SHA256 \
  --java "$e672_java" --jars "$e672_jars" --archive "$e672_archive" \
  --v2-concordance-receipt "$e672_v2_receipt" --scope framing-only \
  --output framing.v4.safe.json
python3.11 -B census_e672_v4.py --stage-sha256 STAGE_SHA256 \
  --java "$e672_java" --jars "$e672_jars" --archive "$e672_archive" \
  --v2-concordance-receipt "$e672_v2_receipt" --scope commissioning \
  --output commissioning.v4.safe.json
```

If commissioning passes, a separate project-capacity invocation uses `--scope project-capacity` plus `--commissioning-receipt commissioning.v4.safe.json --commissioning-sha256 EXACT_SHA256`. No raw ledger records, annotations or source table payloads are part of the artifact.

[Framing amendment](FRAMING_E672_V3.md) · [V2 parser amendment](COMPATIBILITY_E672_V2.md) · [Original scientific prospect](PROSPECTIVE_E672.md)
