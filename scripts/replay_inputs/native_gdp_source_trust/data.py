"""Reconstruct paired anonymous GDP forecast revisions from pinned public workbooks."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

PINS = {
    "first_second_third_rgdp.xlsx": "0e93ba6e1d72960bfbe58392f457e6612a06546069527b60838ee31639cf4c92",
    "individual_rgdp.xlsx": "a2b9e43a3d8aaa2d25ad0c5c5ac53f24d8d67c22c57ea634ff2f65cf836613db",
    "release_dates.txt": "b5dd7c4c4b9114e455c3cce4aa55f6d90283e10b6fd34d781e46f2533812f390",
}


def quarter(year, number):
    assert 1 <= number <= 4
    return 4 * year + number - 1


def name(date):
    return f"{date // 4}Q{date % 4 + 1}"


START = quarter(1996, 2)
ROLES = {
    "train": (START, quarter(2012, 2)),
    "dev": (quarter(2013, 1), quarter(2017, 2)),
    "test": (quarter(2018, 1), quarter(2026, 2)),
}


def sheets(path, sheet):
    with ZipFile(path) as book:
        xml = ET.fromstring(book.read("xl/workbook.xml"))
        titles = [s.get("name") for s in xml.findall(".//{*}sheet")]
        strings = ["".join(t.text or "" for t in s.findall(".//{*}t"))
                   for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        body = ET.fromstring(book.read(f"xl/worksheets/sheet{titles.index(sheet) + 1}.xml"))
        for row in body.findall(".//{*}row"):
            fields = {}
            for cell in row.findall("{*}c"):
                value = cell.find("{*}v")
                if value is not None:
                    text = value.text
                    col = re.match(r"[A-Z]+", cell.get("r")).group()
                    fields[col] = strings[int(text)] if cell.get("t") == "s" else text
            yield fields


def number(value):
    if not value or value.startswith("#") or value.upper() in {"NA", "N/A"}:
        return np.nan
    return float(value)


def calendar(path):
    year = None
    dates = {}
    excluded = set()
    row = re.compile(r"^(?:(\d{4}) )?\s*Q([1-4])\s+(\d+/\d+/\d+)(\**)\s+(\d+/\d+/\d+)(\**)")
    for line in path.read_text().splitlines():
        match = row.match(line)
        if match is None:
            continue
        stated, q, due, first_flag, release, second_flag = match.groups()
        year = int(stated) if stated else year
        date = quarter(year, int(q))
        clock = [datetime.strptime(d, "%m/%d/%y").date() for d in (due, release)]
        assert clock[0] <= clock[1] and all(t.year == year for t in clock)
        dates[date] = [t.isoformat() for t in clock]
        if first_flag or second_flag:
            excluded.add(date)
    assert all(q in dates for q in range(START - 1, ROLES["test"][1] + 1))
    return dates, excluded


def read(source):
    for filename, expected in PINS.items():
        assert sha256((source / filename).read_bytes()).hexdigest() == expected, filename
    dates, excluded = calendar(source / "release_dates.txt")
    survey = defaultdict(dict)
    rows = sheets(source / "individual_rgdp.xlsx", "RGDP")
    header = next(rows)
    assert tuple(header[c] for c in "ABCEFG") == ("YEAR", "QUARTER", "ID", "RGDP1", "RGDP2", "RGDP3")
    for row in rows:
        if not row.get("A"):
            continue
        q = quarter(int(float(row["A"])), int(float(row["B"])))
        if q not in dates or q in excluded or q < START - 1:
            continue
        respondent = int(float(row["C"]))
        levels = np.array([number(row.get(c)) for c in "EFG"])
        assert respondent not in survey[q], (name(q), respondent)
        with np.errstate(invalid="ignore", divide="ignore"):
            growth = np.where((levels[:-1] > 0) & (levels[1:] > 0),
                              100 * ((levels[1:] / levels[:-1]) ** 4 - 1), np.nan)
        survey[q][respondent] = growth
    rows = list(sheets(source / "first_second_third_rgdp.xlsx", "DATA"))
    assert [rows[4][c] for c in "ABCDE"] == ["Date", "First", "Second", "Third", "Most_Recent"]
    labels = {}
    for row in rows[5:]:
        date = row.get("A", "")
        if re.fullmatch(r"\d{4}:Q[1-4]", date):
            q = quarter(int(date[:4]), int(date[-1]))
            labels[q] = [number(row.get(c)) for c in "BCD"]
    reports = {}
    for q in sorted(survey):
        earlier = survey.get(q - 1, {})
        if q - 1 not in dates:
            continue
        assert dates[q - 1][1] < dates[q][0]
        reports[q] = {i: np.array([earlier[i][1], row[0]]) for i, row in survey[q].items()
                      if i in earlier and np.isfinite(earlier[i][1]) and np.isfinite(row[0])}
    return reports, labels, dates, excluded


def fold(i):
    identity = f"kam-spf-rgdp-20261205:{i}".encode()
    return int.from_bytes(sha256(identity).digest()[:4], "big") % 4


def audit(reports, labels, i, q):
    trail = np.zeros((12, 5), dtype=np.float32)
    for pos, old_q in enumerate(range(q - 14, q - 2)):
        old = reports.get(old_q, {}).get(i)
        third = labels.get(old_q, [np.nan] * 3)[2]
        if old is not None and np.isfinite(third):
            er = np.clip((old - third) / 4., -5., 5.)
            trail[pos] = [1., er[0], er[1], abs(er[1]), abs(er[0]) - abs(er[1])]
    return trail


def select(values, truth):
    errors = np.abs(values - truth)
    if np.isclose(*errors, rtol=0., atol=1e-10):
        return .5
    return float(errors[0] < errors[1])


def split(reports, labels, role, held_fold):
    low, high = ROLES[role]
    arrays = defaultdict(list)
    for q in range(low, high + 1):
        official = labels.get(q, [np.nan] * 3)
        if not np.isfinite(official[2]):
            continue
        candidates = {r: v for r, v in reports.get(q, {}).items()
                      if (fold(r) == held_fold) == (role == "test")}
        if len(candidates) < 2:
            continue
        recent = [x[2] for t, x in labels.items() if q - 6 <= t <= q - 3 and np.isfinite(x[2])]
        if not recent:
            continue
        matrix = np.stack(list(candidates.values()))
        median = np.median(matrix, axis=0)
        spread = np.mean(np.abs(matrix - median), axis=0)
        common = np.clip(np.r_[median, spread, np.mean(recent), recent[-1]] / 4, -8, 8)
        history = {i: audit(reports, labels, i, q) for i in candidates}
        for a, b in combinations(sorted(candidates), 2):
            pair = np.stack((candidates[a], candidates[b]))
            if abs(pair[0, 1] - pair[1, 1]) < .10:
                continue
            # Neutral source order from a separate deterministic hash independent of forecast values.
            if sha256(f"{q}:{a}:{b}".encode()).digest()[0] % 2:
                a, b = b, a
                pair = pair[::-1]
            old, latest = pair.T
            midpoint = latest.mean()
            revision = latest - old
            direction = np.sign(latest - midpoint)
            per_source = np.stack((old, latest, revision, latest - midpoint,
                                   old - median[0], latest - median[1]), axis=1) / 4
            arrays["history"].append([history[a], history[b]])
            arrays["quotes"].append(np.clip(per_source, -8, 8))
            arrays["signed"].append(np.clip(revision * direction / 4, -8, 8))
            arrays["common"].append(common)
            arrays["side"].append(direction)
            arrays["labels"].append([select(latest, official[2]),
                                    select(latest, official[0]) if np.isfinite(official[0]) else np.nan])
            arrays["q"].append(q)
            arrays["sources"].append([a, b])
    return {k: np.asarray(v, dtype=np.int32 if k in {"q", "sources"} else np.float32)
            for k, v in arrays.items()}


def prepare(source, output):
    reports, labels, dates, excluded = read(source)
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"source_sha256": PINS, "excluded_surveys": [name(q) for q in sorted(excluded)], "folds": {}}
    for held_fold in range(4):
        roster = {}
        receipt["folds"][held_fold] = roster
        seen = {}
        for role in ROLES:
            arr = split(reports, labels, role, held_fold)
            seen[role] = set(arr["sources"].ravel())
            same_mask = (arr["history"][:, 0, :, 0] == arr["history"][:, 1, :, 0]).all(1)
            path = output / f"{role}-{held_fold}.npz"
            np.savez_compressed(path, **arr)
            roster[role] = {
                "quarters": len(set(arr["q"])), "rows": len(arr["q"]), "sources": len(seen[role]),
                "first_target": name(int(arr["q"].min())), "last_target": name(int(arr["q"].max())),
                "matched_masks": int(same_mask.sum()),
                "mean_audits": float(arr["history"][..., 0].sum(-1).mean()),
                "tape_sha256": tape_digest(arr),
            }
        assert not seen["test"] & (seen["train"] | seen["dev"])
    (output / "source-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def tape_digest(arrays):
    digest = sha256()
    for k, v in sorted(arrays.items()):
        digest.update(k.encode())
        digest.update(v.tobytes())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
