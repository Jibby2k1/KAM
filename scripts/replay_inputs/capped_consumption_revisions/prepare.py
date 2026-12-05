"""Adapt the checked GDP tape builder to new real-consumption forecasts."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from data import ROLES, START, calendar, name, number, quarter, sheets, split, tape_digest

PINS = {
    "first_second_third_rcon.xlsx": "d964873abfe28365679dacc05e4fd8aa34c387751bc327f9702b9a386777d82a",
    "individual_rconsum.xlsx": "640d8988873edb6fcea7c32dd158737fdb3e8b64a9af11f6a6760cc454506df8",
    "release_dates.txt": "b5dd7c4c4b9114e455c3cce4aa55f6d90283e10b6fd34d781e46f2533812f390",
}


def sources(root):
    for filename, checksum in PINS.items():
        assert sha256((root / filename).read_bytes()).hexdigest() == checksum, filename
    dates, excluded = calendar(root / "release_dates.txt")
    survey = defaultdict(dict)
    rows = sheets(root / "individual_rconsum.xlsx", "RCONSUM")
    header = next(rows)
    assert [header[c] for c in "ABCEFG"] == ["YEAR","QUARTER","ID","RCONSUM1","RCONSUM2","RCONSUM3"]
    for row in rows:
        if not row.get("A"):
            continue
        q = quarter(int(float(row["A"])), int(float(row["B"])))
        if q not in dates or q in excluded or q < START - 1:
            continue
        idx = int(float(row["C"]))
        assert idx not in survey[q]
        vals = np.array([number(row.get(k)) for k in "EFG"])
        with np.errstate(invalid="ignore", divide="ignore"):
            survey[q][idx] = np.where((vals[:-1] > 0) & (vals[1:] > 0),
                                       100 * ((vals[1:] / vals[:-1]) ** 4 - 1), np.nan)
    official = list(sheets(root / "first_second_third_rcon.xlsx", "DATA"))
    assert "(RCON)" in official[0]["A"] and "Q/Q Growth (Annual Rate, Percentage Points)" == official[1]["A"]
    assert [official[4][k] for k in "ABCD"] == ["Date","First","Second","Third"]
    labels = {}
    for row in official[5:]:
        q = row.get("A","")
        if re.fullmatch(r"\d{4}:Q[1-4]",q):
            labels[quarter(int(q[:4]),int(q[-1]))] = [number(row.get(k)) for k in "BCD"]
    forecasts = {}
    for q in sorted(survey):
        prev = survey.get(q - 1,{})
        if q - 1 not in dates:
            continue
        assert dates[q - 1][1] < dates[q][0]
        forecasts[q] = {i:np.array([prev[i][1], cur[0]]) for i,cur in survey[q].items()
                        if i in prev and np.isfinite(prev[i][1]) and np.isfinite(cur[0])}
    return forecasts, labels, excluded


def write(source,out):
    reports, labels, excluded = sources(source)
    out.mkdir(parents=True,exist_ok=True)
    entries = {}
    for fold in range(4):
        ids = {}
        for role in ROLES:
            arr = split(reports,labels,role,fold)
            dates = arr["q"]
            ids[role] = set(arr["sources"].ravel())
            large = (4 * np.abs(arr["signed"]).max(1)) >= 2
            key = f"{role}-{fold}"
            np.savez_compressed(out/f"{key}.npz",**arr)
            entries[key] = {"quarters":len(set(dates)), "rows":len(dates), "ids":len(ids[role]),
                            "large_rows":int(large.sum()),"large_quarters":len(set(dates[large])),
                            "first_quarter":name(int(dates.min())), "last_quarter":name(int(dates.max())),
                            "tape_sha256":tape_digest(arr)}
        assert not ids["test"] & (ids["train"] | ids["dev"])
    (out/"receipt.json").write_text(json.dumps({"sources":PINS,"roles":entries,
                                               "excluded":[name(q) for q in sorted(excluded)]},
                                              indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("tapes",type=Path)
    a=p.parse_args()
    write(a.source,a.tapes)
