"""Audit same-target revision coverage in the NHC archive without grading outcomes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path


# Exclude consensus and do not treat aliases or two configurations as independent families.
FAMILIES = {
    "GFS": ("AVNI", "GFSI"),
    "ECMWF": ("EMXI",),
    "UKMET": ("UKMI",),
    "COAMPS": ("CTCI",),
    "HWRF": ("HWFI",),
    "HMON": ("HMNI",),
    "HAFS": ("HFAI", "HFBI"),
}
STEP = timedelta(hours=6)
TROPICAL = {"TD", "TS", "HU", "SD", "SS"}


def records(path):
    with gzip.open(path, "rt", encoding="ascii", errors="replace") as handle:
        for line in handle:
            cols = [x.strip() for x in line.split(",")]
            if len(cols) < 11:
                continue
            yield cols


def position(lat, lon):
    if not lat or not lon or not lat[:-1].isdigit() or not lon[:-1].isdigit():
        return None
    if lat[-1] not in "NS" or lon[-1] not in "EW":
        return None
    x = int(lat[:-1]) * (1 if lat[-1] == "N" else -1)
    y = int(lon[:-1]) * (1 if lon[-1] == "E" else -1)
    return (x, y) if (x or y) and abs(x) <= 900 and abs(y) <= 1800 else None


def load(path, techniques, horizons, tropical_only=False):
    result = defaultdict(set)
    for row in records(path):
        if row[4] not in techniques or not row[5].isdigit() or int(row[5]) not in horizons:
            continue
        if tropical_only and row[10] not in TROPICAL:
            continue
        loc = position(row[6], row[7])
        if loc is not None:
            result[(datetime.strptime(row[2], "%Y%m%d%H"), row[4], int(row[5]))].add(loc)
    # Wind-radii lines repeat center positions. Drop keys with conflicting centers.
    return {key: next(iter(rows)) for key, rows in result.items() if len(rows) == 1}, sum(
        len(rows) > 1 for rows in result.values())


def roster(a_path, b_path):
    aids, conflicts = load(a_path, {t for names in FAMILIES.values() for t in names} | {"OFCL", "OFCO"},
                           {0, 24, 36})
    best, best_conflicts = load(b_path, {"BEST"}, {0}, tropical_only=True)
    issued = {cycle for cycle, m, tau in aids if m in {"OFCL", "OFCO"} and tau == 0}
    rows = Counter()
    patterns = Counter()
    changed = Counter()
    for cycle in issued:
        if cycle - 2 * STEP not in issued or (cycle + 4 * STEP, "BEST", 0) not in best:
            continue
        present = []
        for family, aliases in FAMILIES.items():
            for name in aliases:
                old, new = (cycle - 2 * STEP, name, 36), (cycle, name, 24)
                if old in aids and new in aids:
                    present.append(family)
                    rows[family] += 1
                    changed[family] += aids[old] != aids[new]
                    break
        if len(present) >= 2:
            patterns["+".join(sorted(present))] += 1
    return {"revisions": dict(rows), "changed": dict(changed), "common_cycles": sum(patterns.values()),
            "common_patterns": dict(patterns), "a_conflicts": conflicts, "b_conflicts": best_conflicts}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    audit = {path.name[1:9]: roster(path, path.with_name("b" + path.name[1:]))
             for path in sorted(args.archive.glob("a*.dat.gz"))}
    args.out.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
