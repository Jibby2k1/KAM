# E641 owner-local WikiSQL development source worker

The worker has no network client and accepts only the registered publisher archive. The root owner separately acquires this exact 26,164,664-byte object. [Pinned publisher archive metadata](https://github.com/salesforce/WikiSQL/blob/cffb423077756d04c1bac5bcd45167c86903fbcb/data.tar.bz2)

Use Python 3.11 or later. Verify the supplied archive size and SHA against SOURCE_LOCK.json. The CLI checks them again before TAR handling.

```sh
shasum -a 256 -c E641_SOURCE.sha256
python3 -B fixture_e641.py > /tmp/e641-generated-replay.safe.json
cmp generated.safe.json /tmp/e641-generated-replay.safe.json
python3 -B qualify_e641.py \
  --stage-sha256 STAGE_DIGEST_FROM_HANDOFF \
  --archive /absolute/owner/path/data.tar.bz2 \
  --output /absolute/owner/path/development-source.safe.json
```

All needed member names are predeclared. Excluded role data are skipped as compressed archive traversal and never interpreted. One technical archive stop or a capacity miss exits 2 and produces a count-only or typed-stop JSON file. The worker owns its ephemeral mode-0700 temporary directory and writes only mode-0600 files. It publishes only the requested fresh aggregate path. Owners can distinguish the exact authenticated source, source-code commitments, development commissioning decision and historical lineage state. The transport lock attests no HTTP ETag, so exact SHA-256 and byte length decide admission.

The generated fixture includes repeated normalized questions with both identical and conflicting programs, two different pages joined through exact row-permuted whole-bank duplication, one strong pair and one singleton pair, an aggregate query, redundant conditions, lowercased WHERE literals, equal numeric values printed in distinct ways, and an intentionally altered SQLite correspondence. Invalid excluded member contents safely pass traversal because those members are never decoded. Nine archive membership, integrity and bounding checks include an attempted symlink to an excluded test member. Generated fixtures do not carry any original row.
