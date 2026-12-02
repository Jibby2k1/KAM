# E396 owner-local capacity audit

The source archive extracts under stage-v1/. Verify the out-of-band manifest digest, then verify the source and run the generated checks with Python 3.11 and local packaging 26.3. This stage reads only the original authenticated owner projections after the preregistration pin check. E390 supplies the prior receipt and assignment code only. No old score computation is called.

    shasum -a 256 -c E396_STAGE.sha256
    python3.11 -B fixture_e396.py \
      --e390-stage /absolute/E390-source \
      --replication-stage /absolute/E383-replication-source \
      --e388-stage /absolute/E388-source

The frozen owner-local command uses four existing private receipts, a fresh absolute output directory and the explicit method digest. It prints one verified aggregate receipt SHA-256.

    python3.11 -B replay_e396.py \
      --e390-stage /absolute/E390-source \
      --replication-stage /absolute/E383-replication-source \
      --e388-stage /absolute/E388-source \
      --commissioning-private /absolute/E383-commissioning/typed-projection.private.json \
      --commissioning-confirmation-private /absolute/E387/confirmation.private.json \
      --replication-private /absolute/E383-replication/replication.private.json \
      --replication-confirmation-private /absolute/E388/confirmation.private.json \
      --output /absolute/fresh/owner-E396 \
      --authorize owner-local-E396-confirmed-same-day-capacity-only \
      --expected-protocol-sha256 2959f7cf2b093c07e23fc9efd606b6d2d3e81a2759acbf58e04eef48e52cc204

The only new native artifact is the transferable count/digest capacity.safe.json. Reserved neighborhood identities, source names, file observations and exact timestamps remain local in the inherited custody. No new private mapping, network access, fit or endpoint regrading is required. [Prospect](PROSPECTIVE_E396.md)
