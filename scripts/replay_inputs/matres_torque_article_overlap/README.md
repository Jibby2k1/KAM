# MATRES and TORQUE match on zero exact article identifiers

The 20 MATRES Platinum article filenames have **zero exact normalized matches** with the 79 article roots used by the earlier KAM TORQUE development audit. The TORQUE roots cover 145 passages. This leaves all 20 Platinum articles potentially available under the ID-only rule and exceeds the eight-article capacity floor. A separate source audit checks text overlap and whether the author edits support the intended comparison. [Frozen rule and source identities](PROTOCOL.md) · [Aggregate receipt](matres-torque-overlap.safe.json)

The audit recovered the pinned Git tree from the published object metadata and projected only the TORQUE passage-ID field from the authenticated source. Generated checks and three independent local replays agreed. The replay output has SHA-256 `b41d16e1ba780958ab7603786eca2b65f0a3af56a6b6f9ca8a27a811a900e7f1`.

```sh
python -B fixture_project_overlap.py
python -B project_overlap.py --metadata "$PLATINUM_TREE_METADATA" \
  --commit-metadata "$PLATINUM_COMMIT_METADATA" \
  --torque-cache "$TORQUE_DEV_CACHE" --out matres-torque-overlap.replay.safe.json
```
