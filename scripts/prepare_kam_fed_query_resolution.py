#!/usr/bin/env python3
"""Freeze unseen archive requests and verify a set-valued exact executor."""

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

from audit_kam_natural_data import digest, words
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from prepare_kam_vintage_revisions import ORDINAL, format_quarter, read_series

PROTOCOL = "kam-ld12-fed-query-resolution-v1"
SPLITS = ("fit", "calibration", "test")
RANGES = {"fit": (2014, 2018), "calibration": (2020, 2024), "test": (2002, 2011)}
VIEWS = ("before", "after", "sham")
CONDITIONS = ("code", "catalog-name", "alias", "relative-cutoff", "ambiguous-cutoff", "ambiguous-alias", "unknown")


def choose(key, options):
    return options[int.from_bytes(sha256(key.encode()).digest()[:8], "big") % len(options)]


def parse_quarter(text):
    absolute = re.fullmatch(r"([0-9]{4}) Q([1-4])", text)
    if absolute:
        year, q = map(int, absolute.groups())
        return 4 * year + q - 1
    ordinal = re.fullmatch(r"the (first|second|third|fourth) quarter of ([0-9]{4})", text)
    if ordinal:
        word, year = ordinal.groups()
        return 4 * int(year) + ORDINAL.index(word)
    raise ValueError(text)


def parse_cutoffs(observation, wording):
    options = []
    for item in wording.split(" or "):
        relative = re.fullmatch(r"([1-9][0-9]*) (quarter|quarters) after the observation quarter", item)
        if relative:
            lag = int(relative.group(1))
            assert (lag == 1) == (relative.group(2) == "quarter")
            options.append(observation + lag)
        else:
            options.append(parse_quarter(item))
    return tuple(sorted(set(options)))


def exact_record(rows, series, obs, cutoff):
    eligible = (row for row in rows if row[0] == series and row[1] == obs
                and max(row[2], row[3]) <= cutoff)
    return max(eligible, key=lambda row: row[2], default=None)


def consensus(records):
    first = next(records, None)
    return first if first is not None and all(record == first for record in records) else None


def execute(rows, codes, observations, cutoffs):
    return consensus(exact_record(rows, code, obs, cutoff)
                     for code in codes for obs in observations for cutoff in cutoffs)


def pull(source, eligibility, candidate_manifest, candidate_data):
    lock = read(candidate_manifest)
    assert digest(eligibility) == lock["eligibility_sha256"]
    assert digest(candidate_data) == lock["candidate_inputs_sha256"]
    items = read(candidate_data)
    assert len(items) == lock["cases"]
    tables = {}
    for code, meta in read(eligibility)["series"].items():
        pin = meta["source"]
        book = source/pin["file"]
        assert digest(book) == pin["sha256"]
        tables[code] = read_series(book, code)
    return items, tables


def registry_checks(spec):
    series, text = set(), set()
    for split in SPLITS:
        c = spec[split]
        codes = set(c["series"])
        assert not series.intersection(codes)
        series.update(codes)
        assert all(len(v) == 4 for v in c["series"].values())
        assert all(len(set(v)) >= 2 and set(v) <= codes for v in c["ambiguous"].values())
        mentions = list(c["ambiguous"]) + c["unknown"] + [x for values in c["series"].values() for x in values]
        normalized = [" ".join(words(m)) for m in mentions]
        assert len(set(normalized)) == len(normalized) and not set(normalized).intersection(text)
        text.update(normalized)


def query_specs(row, registry):
    code, obs, cutoff, identity = (row[key] for key in ("series", "observation", "cutoff", "id"))
    name, *aliases = registry["series"][code]
    alias = choose(identity+":alias", aliases)
    unknown = choose(identity+":unknown", registry["unknown"])
    collision = sorted((a, c) for a,c in registry["ambiguous"].items() if code in c)
    absolute = format_quarter(cutoff, "canonical")
    lag = cutoff - obs
    relative = f"{lag} {'quarter' if lag == 1 else 'quarters'} after the observation quarter"
    ambiguous = format_quarter(cutoff-1, "paraphrase") + " or " + format_quarter(cutoff, "paraphrase")
    examples = [
        ("code", code, [code], absolute),
        ("catalog-name", name, [code], absolute),
        ("alias", alias, [code], absolute),
        ("relative-cutoff", alias, [code], relative),
        ("ambiguous-cutoff", alias, [code], ambiguous),
        ("unknown", unknown, [], relative),
    ]
    if collision:
        wording, choices = choose(identity+":ambiguity", collision)
        examples.append(("ambiguous-alias", wording, choices, relative))
    for kind, mention, codes, stated in examples:
        observation = format_quarter(obs, "paraphrase" if kind!="code" else "canonical")
        yield ({"id":identity+"-"+kind, "episode":identity, "kind":kind, "measure":mention,
                "observed":observation, "available_by":stated},
               {"codes":sorted(codes), "obs":obs, "cutoffs":[cutoff-1,cutoff] if kind=="ambiguous-cutoff" else [cutoff]})


def episode_rows(case, tables, codes):
    target, obs, cutoff = (case[field] for field in ("series", "observation", "cutoff"))
    rows = []
    for code in codes:
        rows.extend((code, obs, pub, pub, value)
                    for pub,value in tables[code].get(obs,{}).items() if obs < pub <= cutoff)
    by_key = {tuple(row[:3]): row for row in rows}
    assert len(by_key) == len(rows)
    runs = {}
    for view in VIEWS:
        active = dict(by_key)
        for index, arrival in case["arrival_edits"][view]:
            code, observed, pub, _base, value = case["events"][index]
            if code in codes:
                key = (code, observed, pub)
                assert active[key][-1] == value
                active[key] = (code, observed, pub, arrival, value)
        runs[view] = sorted(active.values())
    assert all(exact_record(runs[v], target, obs, cutoff) for v in VIEWS)
    return runs


def freeze(work, registry_path, previous, prior_tables, test, test_tables, split_pins):
    spec = read(registry_path)
    registry_checks(spec)
    work.mkdir(parents=True,exist_ok=True)
    profiles = {p:{code:variants[0] for code,variants in spec[p]["series"].items()} for p in SPLITS}
    train_text = {p:[{"measure":text,"codes":[code]} for code,variants in spec[p]["series"].items() for text in variants[1:]] +
                  [{"measure":text,"codes":sorted(codes)} for text,codes in spec[p]["ambiguous"].items()] +
                  [{"measure":text,"codes":[]} for text in spec[p]["unknown"]] for p in SPLITS[:2]}
    new = {"profiles":profiles, "mentions":sorted({x["measure"] for p in SPLITS[:2] for x in train_text[p]}),
           "query_cutoff_interface":"given measure span, given observed-quarter phrase, given cutoff phrase"}
    paths = {}
    with closing(sqlite3.connect(":memory:")) as sql:
        sql.execute("CREATE TABLE records(code TEXT, obs INT, pub INT, arrival INT, val TEXT, "
                    "PRIMARY KEY (code, obs, pub)) WITHOUT ROWID")
        for split in SPLITS:
            cohort, tables = (test,test_tables) if split=="test" else (previous,prior_tables)
            codes = set(profiles[split])
            first,last = RANGES[split]
            selected = [c for c in cohort if c["series"] in codes and first <= c["observation"]//4 <= last]
            assert {c["series"] for c in selected} == codes
            rows, labels, stores = [], [], {}
            for case in selected:
                identity = case["id"]
                states = episode_rows(case,tables,codes)
                stores[identity] = states
                specs = list(query_specs(case,spec[split]))
                assert len(specs) == len({u["kind"] for u,_ in specs})
                expected_base = {v:Decimal(exact_record(states[v],case["series"],case["observation"],case["cutoff"])[-1])
                                 for v in VIEWS}
                assert expected_base["before"] == expected_base["sham"] != expected_base["after"]
                for request, truth in specs:
                    obs = parse_quarter(request["observed"])
                    points = parse_cutoffs(obs,request["available_by"])
                    assert obs == truth["obs"] and points == tuple(truth["cutoffs"])
                    releases = {}
                    for view, store in states.items():
                        sql.execute("DELETE FROM records")
                        sql.executemany("INSERT INTO records VALUES (?,?,?,?,?)",store)
                        from_sql = consensus(sql.execute(
                            "SELECT code,obs,pub,arrival,val FROM records WHERE code=? AND obs=? "
                            "AND pub<=? AND arrival<=? ORDER BY pub DESC LIMIT 1",(code,obs,end,end)).fetchone()
                                             for code in truth["codes"] for end in points)
                        found = execute(store,truth["codes"],(obs,),points)
                        assert from_sql == found
                        releases[view] = list(found[:3]) + [found[-1]] if found else None
                    if request["kind"]=="ambiguous-cutoff":
                        assert releases["before"] is not None and releases["after"] is None
                    if request["kind"] in ("ambiguous-alias","unknown"):
                        assert all(release is None for release in releases.values())
                    rows.append(request)
                    labels.append({"id":request["id"],"episode":identity,**truth,"result":releases})
            assert len({x["id"] for x in rows}) == len(rows)
            public, oracle, store = (work/f"{split}-{part}.json" for part in ("queries","gold","stores"))
            for p,data in ((public,rows),(oracle,labels),(store,stores)):
                write_json(p,data)
            paths[split] = {"query_sha256":digest(public),"gold_sha256":digest(oracle),"store_sha256":digest(store),
                            "archive_addresses":len(selected),"series":sorted(codes),
                            "observation_year_range":RANGES[split],"requests":dict(Counter(r["kind"] for r in rows)),
                            "sql_verified_views":len(rows)*len(VIEWS)}
            new["mentions"].extend(r["measure"] for r in rows)
    new["mentions"] = sorted(set(new["mentions"]))
    blind, labeled = work/"blind-encoding.json", work/"fit-calibration-mentions.json"
    write_json(blind,new)
    write_json(labeled,train_text)
    write_json(work/"manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
                                    "registry_sha256":digest(registry_path),"archive_pins":split_pins,
                                    "blind_sha256":digest(blind),"calibration_mentions_sha256":digest(labeled),
                                    "splits":paths,"test_outcomes_in_gpu_inputs":False,
                                    "authored_queries_use_publisher_defined_series":True})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "registry", "prior_sources", "prior_eligibility", "prior_manifest", "prior_candidates",
                 "test_sources", "test_eligibility", "test_manifest", "test_candidates"):
        ap.add_argument(name,type=Path)
    args = ap.parse_args()
    old, old_tables = pull(args.prior_sources,args.prior_eligibility,args.prior_manifest,args.prior_candidates)
    newer, new_tables = pull(args.test_sources,args.test_eligibility,args.test_manifest,args.test_candidates)
    assert {c["id"] for c in old}.isdisjoint(c["id"] for c in newer)
    freeze(args.work,args.registry,old,old_tables,newer,new_tables,
           {"fit_and_calibration":digest(args.prior_manifest),"test":digest(args.test_manifest)})
