#!/usr/bin/env python3
"""Freeze separated historical fits and calibration for the revision memory probe."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from prepare_kam_revision_update_pairs import inspect, prepare
from prepare_kam_eurostat_vintages import INDICATORS

PROTOCOL = "kam-ld12-revision-matched-split-v1"
EXTRA = ("BG", "EE", "EL", "HR", "LT", "LU", "LV", "MT", "NO")
HOLDS = (2, 2, 3)
N_NOISE = 12
SETS = {
    "fit": ((2021, 2022), (date(2021, 1, 1), date(2023, 12, 31))),
    "calibration": ((2024,), (date(2024, 1, 1), date(2025, 12, 31))),
}


def stable(*parts):
    return sha256(repr(parts).encode()).digest()


def split_countries(source_specs):
    fit, test = set(), set()
    for index, ((_, indicator, geos), count) in enumerate(zip(source_specs, HOLDS, strict=True)):
        names = geos or INDICATORS[indicator][1]
        choices = sorted(names, key=lambda name: stable(PROTOCOL, index, name))
        test.update(choices[:count])
        fit.update(choices[count:])
    assert len(fit) == 14 and len(test) == 7 and fit.isdisjoint(test)
    return {"fit": fit, "calibration": test}


def catalog(sources, years, countries, publications):
    rows = defaultdict(set)
    allowed = tuple(d.toordinal() for d in publications)
    for path, indicator, geos in sources:
        _, _, histories = inspect(path, indicator, geos)
        for (country, month), history in histories.items():
            if country in countries and month//12 in years:
                rows[indicator].update((country, month, pub, pub, v) for pub, v in history
                                       if allowed[0] <= pub <= allowed[1])
    return rows


def add_controls(case, archive, countries):
    cid = case["id"]
    year, month = map(int, case["observation"].split("-"))
    target = case["country"], year*12+month-1
    assert target[0] in countries
    cutoff = case["publication_and_knowledge_cutoff"]
    seen = {tuple(row[:3]) for row in case["memory_events"]}
    distractors = defaultdict(list)
    for row in archive[case["indicator"]]:
        if row[:2] != target and row[:3] not in seen and row[2] <= cutoff:
            distractors[row[:2]].append(row)

    def rank(row):
        return (row[0] != target[0] and row[1] != target[1], abs(row[1]-target[1]), cutoff-row[2],
                stable(PROTOCOL, cid, row[:3]))

    picks = sorted((min(v,key=rank) for v in distractors.values()),key=rank)[:N_NOISE]
    if len(picks) < N_NOISE:
        return None
    rows = case["memory_events"] + picks
    assert len({tuple(r[:3]) for r in rows}) == len(rows)
    case = case | {"memory_events": rows, "added_distractors": len(picks)}
    return case


def run(work, source_specs, source_lock):
    reference = read(source_lock)
    keys = ("unemployment", "industry-group1", "industry-group2")
    for key, (path, _, _) in zip(keys, source_specs, strict=True):
        assert digest(path) == reference["sources"][key]["source_sha256"]
    work.mkdir(parents=True, exist_ok=True)
    countries = split_countries(source_specs)
    partitions = {}
    all_ids, old_raw_rows = set(), set()
    for mode, (years, publication_window) in SETS.items():
        selected = countries[mode]
        pairs, labels, _ = prepare(source_specs, years=years, countries=selected,
                                   publication_window=publication_window)
        tables = catalog(source_specs, years, selected, publication_window)
        labels_by_id = {r["id"]:r for r in labels}
        result, gold = [], []
        raw_rows = set()
        for candidate in pairs:
            case = add_controls(candidate, tables, selected)
            if case is None:
                continue
            result.append(case)
            gold.append(labels_by_id[case["id"]])
            cutoff = case["publication_and_knowledge_cutoff"]
            country, obs = case["country"], case["observation"]
            y, m = map(int, obs.split("-"))
            key = (country,y*12+m-1)
            arrival_edits = case["arrival_edits"]
            for view, edits in arrival_edits.items():
                patch = dict(edits)
                visible = [(j,row) for j,row in enumerate(case["memory_events"])
                           if row[2] <= cutoff and patch.get(j,row[3]) <= cutoff]
                target = max((r[2],j,r[-1]) for j,r in visible if tuple(r[:2]) == key)
                assert target[-1] == labels_by_id[case["id"]]["answers"][view]
            for record in case["memory_events"]:
                assert record[0] in selected and record[1]//12 in years
                assert publication_window[0].toordinal() <= record[2] <= publication_window[1].toordinal()
                raw_rows.add((case["indicator"], *record))
        ids = {r["id"] for r in result}
        assert len(ids) == len(result) and ids.isdisjoint(all_ids) and raw_rows.isdisjoint(old_raw_rows)
        all_ids.update(ids)
        old_raw_rows.update(raw_rows)
        assert len(result) >= (120 if mode=="fit" else 35), (mode,len(result))
        # Store the oracle in its own file. The encoder consumes the inputs only.
        p, g = work/f"{mode}-inputs.json", work/f"{mode}-oracle.json"
        write_json(p,result)
        write_json(g,gold)
        partitions[mode] = {
            "country_codes":sorted(selected), "observation_years":years,
            "published_window":[d.isoformat() for d in publication_window],
            "pairs":len(result), "pre_distractor_pairs":len(pairs),
            "by_indicator":dict(Counter(r["indicator"] for r in result)),
            "by_month":dict(sorted(Counter(r["observation"] for r in result).items())),
            "inputs_sha256":digest(p), "oracle_sha256":digest(g),
        }
    write_json(work/"revision-update-training-manifest.json", {
        "protocol":PROTOCOL, "source_sha256":digest(Path(__file__)),
        "pair_builder_sha256":digest(Path(__file__).with_name("prepare_kam_revision_update_pairs.py")),
        "earlier_archive_receipt_sha256":digest(source_lock), "partitions":partitions,
        "distractors_per_case":N_NOISE, "country_observation_publication_and_record_separation_verified":True,
        "independent_Fed_outcomes_used":False,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("unemployment","industry","other_industry","source_lock","work"):
        ap.add_argument(name,type=Path)
    a = ap.parse_args()
    run(a.work,((a.unemployment,"unemployment",None),(a.industry,"industry",None),
                (a.other_industry,"industry",EXTRA)),a.source_lock)
