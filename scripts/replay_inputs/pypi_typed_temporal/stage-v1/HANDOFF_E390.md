# E390 owner-local replay

The archive extracts beneath stage-v1/. Read PROSPECTIVE_E390.md for the complete method and review the exact safe parent receipts in parents/. The original source stages and owner-private files remain in their existing local custodial directories. Reuse Python 3.11 with local packaging 26.3.

    shasum -a 256 -c E390_STAGE.sha256
    python3.11 -B fixture_e390.py \
      --replication-stage /absolute/E383-replication-source \
      --e388-stage /absolute/E388-source

Run the offline owner command once under the frozen protocol after the source and generated fixture checks.

    python3.11 -B replay_e390.py \
      --replication-stage /absolute/E383-replication-source \
      --e388-stage /absolute/E388-source \
      --commissioning-private /absolute/E383-commissioning/typed-projection.private.json \
      --commissioning-confirmation-private /absolute/E387/confirmation.private.json \
      --replication-private /absolute/E383-replication/replication.private.json \
      --replication-confirmation-private /absolute/E388/confirmation.private.json \
      --output /absolute/fresh/owner-E390 \
      --authorize owner-local-E390-replay-confirmed-PyPI \
      --expected-protocol-sha256 ed37948c213355a1db349124cf2384ac8803617536d6c7771b54d8b91ffd3810

Only comparison.safe.json is transferable. It has disjoint role counts, same-budget route aggregates and paired project intervals. The program prints the aggregate SHA-256. The separate replay.private.json holds the nonce and version-hiding salted assignments. No source contact, model execution, or Git use is part of this command. [Frozen method](PROSPECTIVE_E390.md)
