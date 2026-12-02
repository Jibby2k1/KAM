# E387 confirmation owner handoff

The source archive extracts under stage-e387-v1/. Verify its out-of-band manifest digest first. The bundled first-round E383 safe receipt carries the exact admissible denominator. It contains no original private projection.

    shasum -a 256 -c E387_STAGE.sha256
    python3.11 -B fixture_e383.py
    python3.11 -B fixture_physical_e383.py
    python3.11 -B fixture_e387.py
    python3.11 -B confirm_e387.py describe

Use Python 3.11 with local packaging 26.3. A separately authorized first confirmation uses the original owner-only E383 projection and chooses a fresh absolute destination under a canonical owner-controlled directory. Its CLI first checks both salted source commitments and independently reconstructs the first report's release states and exact census. It then resolves only the accepted nine paths.

    python3.11 -B confirm_e387.py confirm \
      --authorize owner-authorizes-E387-nine-admitted-PyPI-commissioning-rereads \
      --expected-protocol-sha256 2e2ac783c43e0639c1ec63e9431b1863847640a800af9d89705fa9297496a524 \
      --expected-parent-sha256 bcabe4be588e72851b386e1c87f66c1a5d6af1d77f9f51b2a6fea36e72ecfbd4 \
      --parent-private /absolute/owner-E383/typed-projection.private.json \
      --output-directory /absolute/fresh/owner-E387

The result has two files. Only confirmation.safe.json is eligible for transfer. Keep confirmation.private.json owner-only. The original E383 output stays in place. A successful receipt requires nine verified and exactly agreeing project prefixes and exact first-stage census replay. The requested paths, file rows, predicates and release clocks remain private. No native replay was run while staging this package. [Confirmation protocol](PROSPECTIVE_E387.md) · [Exact first-round safe parent](E383_FIRST_ROUND.safe.json)
