"""Calibrate and test batchwise pooled-sign verification from unlocked commissioning only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import pack, unpack


E155_COMM_WIRE = "79a9d45a78176e472519441111fe0ecc1afbc0c8ba3e2410f7848c0cc9981006"
E155_COMM_OUTPUT = "407fcc7d7e018780907b9a31973f761b15cbc632ef9a8ba93b85940ad2ed383d"
E155_ADMISSION = "ca81af041571dafc87dca34b8e3c0c511917f308647b9084a3d58cf346fb62ec"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def authenticated(path, wanted):
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == wanted
    return json.loads(payload)


def float_bits(bits):
    return unpack(">f", pack(">I", bits))[0]


def pooled(output):
    margin = [float_bits(a) - float_bits(b) for a, b in output]
    assert len(margin) % 2 == 0 and all(isfinite(x) for x in margin)
    return [(first - second) / 2 for first, second in zip(margin[::2], margin[1::2])]


def sign(m):
    return (m > 0) - (m < 0)


def accepted(margins, radius):
    assert margins and radius >= 0 and all(isfinite(value) for value in margins)
    return all(abs(value) > radius for value in margins)


def verify_fixture():
    from fractions import Fraction
    from itertools import product

    states = [Fraction(i, 4) for i in range(-4, 5)]
    cells = 0
    for radius, a, b, ref_a, ref_b in product(states[4:], states, states, states, states):
        if max(abs(a - ref_a), abs(b - ref_b)) > radius:
            continue
        route = (a, b) if accepted((a, b), radius) else (ref_a, ref_b)
        assert tuple(map(sign, route)) == (sign(ref_a), sign(ref_b))
        cells += 1
    assert not accepted((0.25, -1), 0.25) and accepted((0.5, -1), 0.25)
    return cells


def calibrate(directory, panel):
    fixtures = verify_fixture()
    provenance = authenticated(directory / "commissioning-admission.json", E155_ADMISSION)
    assert provenance["commissioning_private_commitment"] == E155_COMM_OUTPUT
    assert provenance["approved"] and not provenance["held_inputs_deserialized"]
    trial = authenticated(directory / "commissioning-private-bits-and-timings.json", E155_COMM_OUTPUT)
    commissioning_panel = authenticated(panel, E155_COMM_WIRE)
    table_groups = []
    for i, table in enumerate(commissioning_panel):
        rows = trial["raw_bits"][f"1:{i}"]
        approx, reference = (pooled(rows[k]) for k in ("shared", "full"))
        assert approx and len(approx) == len(reference)
        start = 0
        boxes = []
        for batch in table["suffix_batches"]:
            length = len(batch) // 2
            assert length in (1, 2)
            end = start + length
            boxes.append((approx[start:end], reference[start:end]))
            start = end
        assert start == len(approx)
        table_groups.append(boxes)
    groups = [x for table in table_groups for x in table]
    assert len(table_groups) == 16 and len(groups) == 73
    assert sum(len(pair[0]) for pair in groups) == 142
    radius = max(abs(a - b) for approx, ref in groups for a, b in zip(approx, ref, strict=True))
    kept = 0
    bad = 0
    for approx, ref in groups:
        if accepted(approx, radius):
            kept += 1
            bad += sum(sign(a) != sign(b) for a, b in zip(approx, ref, strict=True))
    return {
        "experiment": "E162",
        "calibrating_only": True,
        "authenticates_before_opening": True,
        "tables": len(table_groups),
        "full_groups": len(groups),
        "claims": sum(len(pair[0]) for pair in groups),
        "chosen_repeat": 1,
        "radius": radius,
        "certificate": "strict pooled-margin comparison; radius is empirical",
        "simulated_full_groups_avoided": kept,
        "simulated_full_groups_avoided_fraction": kept / len(groups),
        "simulated_pooled_sign_or_tie_changes": bad,
        "cpu_admitted": kept / len(groups) >= 0.25 and bad == 0,
        "synthetic_fixture_cells": fixtures,
        "held_inputs_and_outputs_opened_by_calibrator": False,
        "commissioning_wire_sha256": E155_COMM_WIRE,
        "commissioning_output_sha256": E155_COMM_OUTPUT,
        "commissioning_admission_sha256": E155_ADMISSION,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--commissioning-inputs", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.run, args.commissioning_inputs), sort_keys=True))
