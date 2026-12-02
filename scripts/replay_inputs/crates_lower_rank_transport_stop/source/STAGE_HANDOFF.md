# E250 transport handoff

Extract the signed archive to a fresh stage and keep raw captures in a new private location. Verify both manifests and reproduce the two offline fixtures.

```sh
sha256sum -c E250_STAGE.sha256
sha256sum -c PRE_METADATA_E250.sha256
python3.11 -B fixture_e250.py | diff - generated-oracle.json
python3.11 -B fixture_transport_e250.py | diff - generated-transport.json
```

An authorized collection uses `python3.11 -B capture_e250.py --output "$fresh_private_capture"`. The complete workflow runs sequentially, persists and reads back the frozen role-separated roster, and opens history only after the identity floor. Optional `--identity-only` stops after the roster and reports zero history requests. Use that option for a census-only authorized run. The full invocation starts in a fresh directory and applies its independent global budget from the beginning. No change to the 12-per-role identity floor, six-per-class temporal component floors, or the original typed source limits is permitted.

The collector writes `aggregate-safe.json`, and only when roles were sealed, `identity-safe.json`. Only those two scoped files are intended for aggregate release. Other files are private by design. On the identity floor stop it issues no history requests. Transport or semantic stops remain part of the record. E247's earlier source stop remains separate.
