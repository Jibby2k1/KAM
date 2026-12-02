# E383 generated-only handoff

The archive extracts under stage-v1/. It contains the frozen twenty-project frame, ten-request commissioning plan, generated projection and matching code, and the prospective protocol. It contains no live HTTP client or native payload.

Use Python 3.11 with an existing local packaging 26.3 installation.

    shasum -a 256 -c E383_STAGE.sha256
    python3.11 -B fixture_e383.py
    python3.11 -B plan_e383.py | cmp - COMMISSIONING_PLAN.safe.json

The fixture checks generated Simple JSON, project and file identity, exact cross-file literal agreement, timestamp and yank dispositions, 68-probe membership, 120 matching comparisons against an independent enumerator, and the project-balanced weights and role gates. [Prospect](PROSPECTIVE_E383.md) · [Project frame](FRAME_E383.json)
