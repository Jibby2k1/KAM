# E383 replication entry point handoff

The source archive extracts beneath stage-replication-v1/. Verify the out-of-band manifest pin and the files before use. With Python 3.11 and local packaging 26.3, run both generated checks and the offline plan.

    shasum -a 256 -c E383_REPLICATION_STAGE.sha256
    python3.11 -B fixture_e387.py
    python3.11 -B fixture_replication_e383.py
    python3.11 -B replicate_e383.py plan | cmp - REPLICATION_PLAN.safe.json

The live mode needs an independently pinned, measured E387 confirmation receipt, a distinct owner decision and both local private inputs. Provide the exact SHA-256 of the measured E387 safe receipt. The auditor independently recomputes first-round and confirmation commitments and requires all prefixes and the prior census to agree before a contact. The output parent stays in owner custody.

    python3.11 -B replicate_e383.py replicate \
      --authorize owner-authorizes-E383-separate-first-replication-after-E387 \
      --expected-replication-sha256 185e1e5f4b1c7d638efae029c5e71a92e296d8f6d9013f901a01c98b6914a282 \
      --confirmation-safe /absolute/owner-E387/confirmation.safe.json \
      --expected-confirmation-sha256 EXACT_MEASURED_CONFIRMATION_SHA256 \
      --first-private /absolute/owner-E383/typed-projection.private.json \
      --confirmation-private /absolute/owner-E387/confirmation.private.json \
      --output-directory /absolute/fresh/owner-E383-replication

Only replication.safe.json can leave the owner directory. A passing first round is provisional pending its own repeat. This stage was prepared and verified entirely with generated fixtures. [Replication prospect](PROSPECTIVE_REPLICATION_E383.md) · [Exact frozen frame](FRAME_E383.json)
