"""Adapt the checked GDP tape builder to new real nonresidential investment forecasts."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from data import ROLES, START, calendar, name, number, quarter, sheets, split, tape_digest

PINS = {
    "first_second_third_rinvbf.xlsx": "ae8895ce1ef09b29ef48ca4e036c8a5e51fa5f12af18b1c4a5caa59cd1f194a5",
    "individual_rnresin.xlsx": "cb8e9805b08ac9a22278b5a21dbf5c15034e735165d81f0223dabc946b20e9b6",
    "release_dates.txt": "b5dd7c4c4b9114e455c3cce4aa55f6d90283e10b6fd34d781e46f2533812f390",
}


def sources(root):
    for filename, checksum in PINS.items():
        assert sha256((root / filename).read_bytes()).hexdigest() == checksum, filename
    dates, excluded = calendar(root / "release_dates.txt")
    survey = defaultdict(dict)
    rows = sheets(root / "individual_rnresin.xlsx", "RNRESIN")
    header = next(rows)
    assert [header[c] for c in "ABCEFG"] == ["YEAR","QUARTER","ID","RNRESIN1","RNRESIN2","RNRESIN3"]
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
    official = list(sheets(root / "first_second_third_rinvbf.xlsx", "DATA"))
    assert "(RINVBF)" in official[0]["A"] and "Q/Q Growth (Annual Rate, Percentage Points)" == official[1]["A"]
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


def volatility(labels,q):
    values = [labels[t][2] for t in range(q-10,q-2) if t in labels and np.isfinite(labels[t][2])]
    return np.std(values) if len(values) >= 4 else np.nan


def context(arr, labels):
    quarters = {q:volatility(labels,int(q)) for q in np.unique(arr["q"])}
    past = np.array([quarters[q] for q in arr["q"]])
    valid = np.isfinite(past)
    arr = {k:v[valid] for k,v in arr.items()}
    # The existing common feature is current mean absolute deviation divided by four.
    # Its inherited ceiling at 32 growth points precedes all four architectures.
    arr["scale_input"] = np.column_stack((past[valid],4*arr["common"][:,3])).astype(np.float32)
    return arr


def thresholds(train):
    _, first = np.unique(train["q"],return_index=True)
    normalizers = np.maximum(np.median(train["scale_input"][first],axis=0),.25)
    rev = 4*np.abs(train["signed"]).max(1)
    _, groups, counts = np.unique(train["q"],return_inverse=True,return_counts=True)
    w = 1/counts[groups]
    order = np.argsort(rev)
    cutoffs = {n:float(rev[order][np.searchsorted(np.cumsum(w[order]),n/100*w.sum())])
               for n in (60,75,80,85,95)}
    return normalizers, cutoffs


def cap(scale, norms):
    v,d = (scale/norms).T
    return np.clip(np.sqrt((1+v)/(1+d)),.25,4.)


def write(source,out):
    reports, labels, excluded = sources(source)
    out.mkdir(parents=True,exist_ok=True)
    entries = {}
    for fold in range(4):
        ids = {}
        arrays = {role:context(split(reports,labels,role,fold),labels) for role in ROLES}
        norm, cutoffs = thresholds(arrays["train"])
        shock_at = cutoffs[80]
        for role,arr in arrays.items():
            dates = arr["q"]
            ids[role] = set(arr["sources"].ravel())
            arr["shock"] = (4*np.abs(arr["signed"]).max(1)) >= shock_at
            arr["cap"] = cap(arr["scale_input"],norm).astype(np.float32)
            arr["augmented"] = np.log1p(arr["scale_input"]/norm).astype(np.float32)
            assert (arr["cap"]>=.25).all() and (arr["cap"]<=4.).all()
            key = f"{role}-{fold}"
            np.savez_compressed(out/f"{key}.npz",**arr)
            entries[key] = {"quarters":len(set(dates)), "rows":len(dates), "ids":len(ids[role]),
                            "shock_rows":int(arr["shock"].sum()),"shock_quarters":len(set(dates[arr["shock"]])),
                            "first_quarter":name(int(dates.min())), "last_quarter":name(int(dates.max())),
                            "normalizers":norm.tolist(),"shock_threshold":shock_at,"candidate_cutoffs":cutoffs,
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
