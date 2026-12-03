# E710 exact replay

Use Python 3.11 or later, with the standard library only. The
[prospect](PROSPECTIVE_E710.md) fixes the generated roster, loss, rate,
comparisons and held readout. The [result](RESULT.md) describes the
analytical recurrence and verified controls.

    shasum -a 256 -c E710_SOURCE.sha256
    python3.11 -B exact_e710.py > replay.safe.json
    cmp replay.safe.json generated.safe.json
    python3.11 -B verify_e710.py replay.safe.json > replay-independent.safe.json
    cmp replay-independent.safe.json independent.safe.json

The main calculation uses rational updates and outward rational
probability enclosures. The independent program replays the full batch
from its own per-key rank tape using Decimal and checks the held-risk
enclosures and information floors.
