# E348 owner handoff

The frozen E347 HEAD receipt identifies the OSM Foundation's documented EU archive target. E348 uses the exact original E344 numbered state windows and caps on that target through a distinct, explicitly authorized transport. It checks capture availability, sequence/timestamp consistency, and declared sizes. No original feasibility result changes. [OSMF operations minutes](https://osmfoundation.org/wiki/Operations/Minutes/2023-10-19) · [Official HTTP rewrite configuration](https://raw.githubusercontent.com/openstreetmap/chef/master/cookbooks/planet/templates/default/apache.erb)

Verify files and run the generated tests offline.

```sh
shasum -a 256 -c E348_STAGE.sha256
python3 -B fixture_e348.py
```

Use a fresh output directory for one separately authorized owner attempt from this package. The E347 receipt must match exact SHA-256 1d8e2ff197bb1b57eda5b02fead2f9ed2585875ed04dbad7398d36812dd5f67b and every required count, scheme, authority and path bin. The diagnostic itself remains separate from E348.

```sh
python3 -B archive_e348.py \
  --e347-safe ../osm_archive_redirect_e347/owner-head-v1.safe.json \
  --output owner-direct-archive-v1 \
  --authorization owner-authorized-e348-direct-osm-metadata-only
```

Exit 0 is metadata feasibility, with at least three complete sized windows across both original source roles and the same original byte admission. Exit 2 preserves a transport or capacity stop. A setup failure prints a generic message and does not start the metadata call sequence. The successful upper envelope is 129 sequential requests, with at least 256 seconds between the first and last request starts, a 12-second hard deadline for every call and 1 MiB aggregate cap. Sane healthy response times may run near five minutes. Unexpected publisher redirection or denial is terminal with no fallback. Only the newest and numbered text state GETs are in scope. All .osc.gz requests are HEAD, and the code disables their response body read operations.

Share only aggregate.safe.json. A positive result can create the owner-only exact state/size metadata inventory that the aggregate commits to. Do not share the raw inventory, state clocks, URLs or individual state digests. No diff data, revision pairs, first-public event timing, scored cases or later phases are authorized or established by E348.
