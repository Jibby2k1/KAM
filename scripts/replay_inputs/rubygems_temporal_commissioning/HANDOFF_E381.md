# E381 source-only handoff

This archive extracts beneath `stage-e381-v1/`. Check the out-of-band manifest pin before verifying its contents. The inherited E378 frame, prospect, Python projection/census and Ruby validator are byte-identical. E381 introduces a digest admission change and its own authorization, output and provenance. The included count-only E378 stop receipt preserves the original chronology. [E381 prospect](PROSPECTIVE_E381.md) · [E378 stop](E378_COMMISSIONING_STOP.safe.json)

```sh
shasum -a 256 -c E381_STAGE.sha256
python3 -B fixture_e381.py
python3 -B stage_e381.py plan | cmp - COMMISSIONING_PLAN_E381.safe.json
```

The generated plan preserves all eight original wire request commitments and limits. For a separately authorized owner run, the following entry point requires a fresh absolute directory beneath an owner-controlled parent. The outgoing User-Agent and all other headers stay byte-identical to the E378 plan. This phase is a separate physical round and has neither a confirmation nor a replication command.

```sh
python3 -B stage_e381.py commissioning-e381 \
  --authorize owner-authorizes-E381-one-distinct-eight-GET-round \
  --expected-frame-sha256 5785de0b13f7fb0a7fa6cbfff6c9e535a5958e45e4ca1dde5bf98ee3cbae255e \
  --expected-protocol-sha256 ef32b5c3017c70d2253aadb55063534ad0b8e354bfd53e5b34dbbe32dc834d7f \
  --output-directory /absolute/fresh/owner-custody
```

Publish only `commissioning-e381.safe.json`, which identifies E381, the pinned E378 stop, capture UTC bounds and passing digest-shape counts. The typed projection stays in owner custody. Digest values, bodies and per-package results are absent from the aggregate. All replay and transport tests in this stage use generated inputs and scripted receives. Live E381 transport and source capacity remain unverified.
