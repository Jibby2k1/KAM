# E347 owner handoff

The OpenStreetMap Foundation publicly documents a replication redirect to its S3 archive. E347 checks the exact documented authority and latest-state path against one HEAD response. The earlier E344 GET stop stays separate. This check cannot establish the earlier GET's destination or certify that the destination serves even one complete state. [OSMF Operations minutes](https://osmfoundation.org/wiki/Operations/Minutes/2023-10-19) · [Deployed redirect issue](https://github.com/openstreetmap/operations/issues/971) · [Publisher web-server configuration](https://raw.githubusercontent.com/openstreetmap/chef/master/cookbooks/planet/templates/default/apache.erb).

Verify the package and rerun the independent no-network tests.

```sh
shasum -a 256 -c E347_STAGE.sha256
python3 -B fixture_e347.py
```

The owner may make the separately approved single request from this directory, after checking the manifest and the E344 safe receipt. Supply a fresh output file. The CLI prints only the receipt SHA-256. Exit 0 means exact HEAD 302 and documented destination. Exit 2 means a recorded transport or admission stop. A preflight failure produces no receipt and makes no attempt.

```sh
python3 -B audit_e347.py \
  --historic-e344-safe ../independent_temporal_source_e344/owner-phase-a-v1/aggregate.safe.json \
  --output owner-head-v1.safe.json \
  --authorization owner-authorized-e347-one-head-only
```

The receipt contains status and enumerated Location classes. It records no raw response header or query. It must show one request attempt, zero redirects followed, retries, numbered or diff requests, and body reads. Neither outcome authorizes a bucket request, state processing or diff access.
