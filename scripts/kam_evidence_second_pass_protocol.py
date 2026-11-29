"""Shared identities and fixed timing sample for the live evidence gate."""
from itertools import product

from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS

PROTOCOL = "kam-evidence-second-pass-latency-v1"
WIDTH = 8192
RUNS = tuple(product(SEEDS, ("flash", "protected")))
MODES = ("single", "mirror-batched", "mirror-serial", "gated")
PER_STRATUM = 16


def choose(questions):
    selection = []
    for linked in (True, False):
        rows = [r for r in questions if r["anchored_foil"] == linked]
        ordered = sorted(rows, key=lambda r: stable(f"{PROTOCOL}:sample:{r['id']}"))[:PER_STRATUM]
        assignment = sorted(ordered, key=lambda r: stable(f"{PROTOCOL}:first:{r['id']}"))
        selection.extend((item["id"], order % 2) for order, item in enumerate(assignment))
    return sorted(selection, key=lambda row: stable(f"{PROTOCOL}:execution:{row[0]}"))
