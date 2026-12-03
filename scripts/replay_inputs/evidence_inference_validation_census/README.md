# Validation evidence feasibility census

This owner-local stage examines candidate support patterns in the pinned author Evidence Inference release. It reads five immutable publisher objects totaling 8,109,301 bytes. The fixed role manifests are checked before any annotation fields. The mixed tables are traversed structurally and only validation fields are interpreted. No article body, role-specific test content, labels for grading or model outcomes enter the result.

The generous strict upper counts an article when two distinct normalized intervention–comparator–outcome identities have any viable evidence group. The stronger upper requires a coherent single-clinician group with two disjoint inclusive spans at both endpoints. Between-endpoint overlap is left possible for the stop decision, because partially overlapping text intervals may still map to distinct exclusive sentence ordinals. The receipt gives a separately stricter sensitivity requiring a coordinate-disjoint cross-endpoint pair. None of these counts verifies exact quotes, unique evidence sentences, rights, source-independence or true same-bank qualification. PMCID role counts from Git and published article counts are reported independently. The two validation-only bounds must reach 40 and 12 respectively before opening article text can become relevant.

The version-one development parser rejected all literal validity flags because it expected numbers. The exact pinned tables serialize Boolean values as `True` and `False`. Version two accepts explicit Boolean true and the numeric value one. The parent run remains recorded as a schema stop. This correction does not change the source, roles, required validity, thresholds, geometry, or the meaning of a valid group.

## Replay

Use Python 3.10+ and the standard library. The example assumes prior authorization for this exact five-object publisher intake. Use a fresh directory under an owner-only local parent. The source download cannot redirect or retry. Git blob hashes and lengths must pass before the census parses anything.

```sh
shasum -a 256 -c E605_STAGE.sha256
python3 -B fixture_e605.py | cmp - generated.safe.json
stage_pin=$(shasum -a 256 E605_STAGE.sha256 | cut -d' ' -f1)
python3 -B fetch_e605.py --stage-sha256 "$stage_pin" --output "$owner_input"
python3 -B census_e605.py --stage-sha256 "$stage_pin" --input "$owner_input" --output "$owner_safe_output"
```

The generated replay covers disjoint role refusal, filtered nonrole fields, invalid flags and contradictory labels, positive and null coherent-group examples, duplicates, reversed identities, and inclusive singleton or boundary spans. The only potentially publishable actual output is the aggregate, after review. [Pinned protocol](PROSPECTIVE_E602.md)
