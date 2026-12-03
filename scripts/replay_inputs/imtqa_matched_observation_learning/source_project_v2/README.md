# Owner E668 source projection · replay v2

This package stages and tests the exact owner-local source projection only. It has no model, encoder assets or native data. The full estimator prospect is pinned by byte SHA. It is also included for independent checking. No native projection was performed while building this package.

Run the supplied generated fixture and verify the source manifest before any new native access. The two bundled ancestor source manifests are independently checked by the entrypoint.

```sh
shasum -a 256 -c E668_SOURCE_STAGE.sha256
python3.11 -B fixture_e668.py --emit /private/tmp/e668-regenerated-source.safe.json
cmp fixture.safe.json /private/tmp/e668-regenerated-source.safe.json
```

The owner must explicitly approve this exact protocol, source stage and parent capacity in a separate mode-0600 JSON receipt. The exact keys and values other than externally pinned stage/protocol/capacity are `study="kam-e668-imtqa-native-learning-projection-v1"`, `status="approved-owner-local-projection"`, `scope="fit-tune-and-blind-assessment"` and `no_remote_transfer=true`. Remaining keys are `source_stage_sha256`, `protocol_sha256` and `e666_capacity_sha256`. The operator supplies the approval hash, exact protocol bytes hash, and a separate mode-0600 32-byte owner random secret with its SHA-256. The secret is used only for role-domain opaque handles.

```sh
python3.11 -B /private/tmp/kam-dec03/imtqa_native_learning_e668/source_project_v2/project_e668.py \
  --stage-sha256 <source-stage-manifest-sha256> \
  --protocol /private/tmp/kam-dec03/imtqa_native_learning_e668/PROSPECTIVE_E668.md \
  --protocol-sha256 84bedd690112f1233bcbc0731832fe1da28f7cd6ca10bb41e73c720957d3ef55 \
  --authorization <owner-approved-projection-json> --authorization-sha256 <authorization-sha256> \
  --owner-secret <owner-only-32-byte-file> --owner-secret-sha256 <secret-sha256> \
  --e666-capacity /private/tmp/kam-dec03/imtqa-observation-owner-e666-v1/capacity-v1/capacity.safe.json \
  --new-capture /private/tmp/kam-dec03/imtqa-observation-owner-e666-v1 \
  --e658-dev-owner /private/tmp/kam-dec03/imtqa-role-owner-e658-v1 \
  --e660-train-table-owner /private/tmp/kam-dec03/imtqa-geometry-owner-e660-v1 \
  --history <exact-owner-E666-history-file> --output <fresh-owner-E668-project-directory>
```

The command emits only the projection and role receipt hashes to stdout. Retain the artifacts in their source and owner scopes as specified in [the packet ABI](SOURCE_ABI_E668.md). This is the source stage, so it grants no model or result-release authority.
