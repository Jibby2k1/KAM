"""Build source- and storm-disjoint track revision tapes from a frozen capture."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from qualify import FAMILIES, STEP, load

GROUPS = (("COAMPS", "GFS", "HWRF"), ("ECMWF", "HMON", "UKMET"))
ROLES = {"train": range(2019, 2023), "dev": (2023,), "test": (2024, 2025)}
HALF_DAY = 2 * STEP
DAY = 4 * STEP


def unit(position):
    lat, lon = np.deg2rad(np.asarray(position) / 10)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def km(a, b):
    u, v = unit(a), unit(b)
    return 6371.0088 * np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)


def local(point, center):
    dx = ((point[1] - center[1] + 1800) % 3600) - 1800
    dy = point[0] - center[0]
    return .111195 * np.array([dx * np.cos(np.deg2rad(center[0] / 10)), dy])


def advisory(aids, cycle):
    return aids.get((cycle, "OFCO", 0), aids.get((cycle, "OFCL", 0)))


def history(aids, cycle, alias):
    hist = np.zeros((15, 4))
    for i, lag in enumerate(range(15, 0, -1)):
        observed = cycle - lag * HALF_DAY
        assert observed <= cycle - HALF_DAY
        prior = observed - DAY
        report = aids.get((prior, alias, 24))
        reference = advisory(aids, observed)
        if report is not None and reference is not None and advisory(aids, prior) is not None:
            hist[i] = [1., *local(report, reference), km(report, reference) / 100]
    return hist


def cases(a_path, b_path):
    storm = a_path.name[1:9]
    aliases = {name for group in GROUPS for key in group for name in FAMILIES[key]}
    aids, _ = load(a_path, aliases | {"OFCL", "OFCO"}, {0, 24, 36})
    truth, _ = load(b_path, {"BEST"}, {0}, tropical_only=True)
    issued = sorted({cycle for cycle, name, tau in aids if tau == 0 and name in {"OFCL", "OFCO"}})
    for cycle in issued:
        target = truth.get((cycle + DAY, "BEST", 0))
        old_center = advisory(aids, cycle - HALF_DAY)
        older_center = advisory(aids, cycle - DAY)
        if target is None or old_center is None or older_center is None:
            continue
        motion = local(old_center, older_center)
        for group, families in enumerate(GROUPS):
            visible = {}
            for name in families:
                for alias in FAMILIES[name]:
                    past = aids.get((cycle - HALF_DAY, alias, 36))
                    current = aids.get((cycle, alias, 24))
                    if past is not None and current is not None:
                        visible[name] = (local(past, old_center), local(current, old_center),
                                         current, history(aids, cycle, alias))
                        break
            if len(visible) < 2:
                continue
            center = np.mean([v[1] for v in visible.values()], axis=0)
            for a, b in combinations(sorted(visible), 2):
                if sha256(f"{storm}:{cycle}:{a}:{b}".encode()).digest()[0] % 2:
                    a, b = b, a
                early, late, p, hist = map(np.stack, zip(visible[a], visible[b], strict=True))
                if np.array_equal(p[0], p[1]):
                    continue
                axis = late[0] - late[1]
                gap = np.linalg.norm(axis)
                axis /= gap
                rev = late - early
                signed = np.array([rev[0] @ axis, -rev[1] @ axis])
                quotes = np.column_stack((early, late, np.linalg.norm(rev, axis=1),
                                          np.linalg.norm(late - center, axis=1),
                                          np.linalg.norm(late - 3 * motion, axis=1), signed))
                same_time_errors = [km(x, target) for x in p]
                tied = abs(same_time_errors[0] - same_time_errors[1]) < 1e-8
                label = .5 if tied else float(same_time_errors[0] < same_time_errors[1])
                yield group, {"history": hist, "quotes": quotes, "signed": signed,
                              "common": [*motion, gap, len(visible)],
                              "labels": label, "storm": storm,
                              "families": [a, b], "cycle": cycle.isoformat()}


def digest(data):
    return sha256(data).hexdigest()


def prepare(root, output):
    pins = json.loads((root / "sources.json").read_bytes())
    assert len(pins) == 252
    for name, pin in pins.items():
        data = (root / name).read_bytes()
        assert len(data) == pin["bytes"] and digest(data) == pin["sha256"], name
    assert {p.name for p in root.glob("*.dat.gz")} == set(pins)
    roles = {y: role for role, ys in ROLES.items() for y in ys}
    collected = defaultdict(lambda: defaultdict(list))
    for name in sorted(k for k in pins if k.startswith("a")):
        role = roles[int(name[5:9])]
        for group, row in cases(root / name, root / ("b" + name[1:])):
            for key, value in row.items():
                collected[(role, group)][key].append(value)
    output.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for (role, group), rows in sorted(collected.items()):
        data = {k: np.asarray(v, dtype=None if k in {"storm", "families", "cycle"} else np.float32)
                for k, v in rows.items()}
        path = output / f"{role}-{group}.npz"
        np.savez_compressed(path, **data)
        h = data["history"][..., 0]
        eligible = (h[:, 0] == h[:, 1]).all(1) & h[:, 0].any(1)
        receipt[f"{role}-{group}"] = {"rows": len(h), "storms": len(set(data["storm"])),
                                     "both_audited": int(h.any(2).all(1).sum()),
                                     "equal_mask": int(eligible.sum()),
                                     "audit_storms": len(set(data["storm"][h.any(2).all(1)])),
                                     "sha256": digest(path.read_bytes())}
        assert set(data["families"].ravel()) == set(GROUPS[group])
    assert all(receipt[f"test-{i}"]["audit_storms"] >= 10 for i in range(2))
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.capture, args.output)
