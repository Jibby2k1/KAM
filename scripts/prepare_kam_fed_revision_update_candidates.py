#!/usr/bin/env python3
"""Construct a sealed candidate pool from independent quarterly vintage workbooks."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from audit_kam_fed_revision_transfer import MAX_LAG, PROTOCOL as ELIGIBILITY_PROTOCOL
from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from prepare_kam_vintage_revisions import format_quarter, read_series

PROTOCOL = "kam-ld12-fed-revision-candidate-pool-v1"
VIEWS = ("before", "after", "sham")


def hash_tuple(*parts):
    return sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def materialize(address, view):
    rows = address["events"].copy()
    for j, arrived in address["arrival_edits"][view]:
        code, obs, published, _, decimal = rows[j]
        rows[j] = (code, obs, published, arrived, decimal)
    return rows


def build(work, eligibility):
    pin = read(eligibility)
    assert pin["protocol"] == ELIGIBILITY_PROTOCOL
    first_year,last_year = pin["year_range_inclusive"]
    assert first_year <= last_year
    assert pin["latest_eligible_release_after_observation_quarters"] == MAX_LAG
    assert pin["workbook_reader_sha256"] == digest(Path(__file__).with_name("prepare_kam_vintage_revisions.py"))
    stocks = {}
    for code, traced in pin["series"].items():
        source = traced["source"]
        book = work / source["file"]
        assert digest(book) == source["sha256"]
        stocks[code] = read_series(book, code)
    episodes, labels = [], []
    with closing(sqlite3.connect(":memory:")) as sql:
        sql.execute("CREATE TABLE releases(series TEXT, observed INT, published INT, arrived INT, value TEXT,"
                    "PRIMARY KEY (series, observed, published)) WITHOUT ROWID")
        for code, observations in sorted(stocks.items()):
            counts = Counter()
            latest = pin["series"][code]["latest_vintage_quarter_index"]
            for obs, history in sorted(observations.items()):
                year, q = divmod(obs,4)
                if not first_year <= year <= last_year or obs + MAX_LAG > latest:
                    continue
                ordered = sorted(history.items())
                eligible = [(v, value) for v, value in ordered if obs < v <= obs + MAX_LAG]
                changes = [(v, value) for (old_v, old), (v, value) in zip(eligible, eligible[1:]) if old != value]
                if not changes:
                    continue
                case_id = f"fed-{code}-{year}-Q{q+1}"
                cutoff, updated = min(changes, key=lambda row: hash_tuple(PROTOCOL, case_id, row[0]))
                earlier = [(code, obs, pub, pub, value) for pub, value in ordered if pub < cutoff]
                assert earlier
                previous = earlier[-1][-1]
                assert previous != updated
                neighbors = [(other, obs, pub, pub, value) for other, other_rows in stocks.items() if other!=code
                             for pub, value in other_rows.get(obs,{}).items() if obs < pub <= cutoff]
                assert neighbors
                sham = min(neighbors,key=lambda row: (cutoff-row[2],hash_tuple(PROTOCOL, case_id, row[:3])))
                target_edit = (len(earlier), cutoff+1)
                sham_edit = (len(earlier)+1, cutoff+1)
                request = (f"Give the latest archived value of series {code} for {format_quarter(obs,'canonical')} "
                           f"available by {format_quarter(cutoff,'canonical')}.")
                case = {"id":case_id,"series":code,"observation":obs,"cutoff":cutoff,"query":request,
                        "query_sha256":sha256(request.encode()).hexdigest(),
                        "events":earlier+[(code, obs, cutoff, cutoff, updated),sham],
                        "arrival_edits":{"before":[target_edit],"after":[],"sham":[target_edit,sham_edit]}}
                expected = {"before":previous,"after":updated,"sham":previous}
                for view in VIEWS:
                    rows = materialize(case,view)
                    sql.execute("DELETE FROM releases")
                    sql.executemany("INSERT INTO releases VALUES (?,?,?,?,?)",rows)
                    answer = sql.execute("SELECT value FROM releases WHERE series=? AND observed=? AND published<=? "
                                         "AND arrived<=? ORDER BY published DESC LIMIT 1",(code,obs,cutoff,cutoff)).fetchone()
                    direct = max((p,val) for s,o,p,a,val in rows if s==code and o==obs and p<=cutoff and a<=cutoff)
                    assert answer == (direct[1],) == (expected[view],)
                episodes.append(case)
                labels.append({"id":case_id,"answers":expected})
                counts[year] += 1
            assert {str(y):n for y,n in counts.items()} == pin["series"][code]["by_observation_year"]
    assert len(episodes) == pin["total_eligible_addresses"] == len({r["id"] for r in episodes})
    return episodes, labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("sources","eligibility","work","manifest"):
        ap.add_argument(field,type=Path)
    a = ap.parse_args()
    episodes, labels = build(a.sources,a.eligibility)
    a.work.mkdir(parents=True,exist_ok=True)
    pairs, gold = a.work/"fed-candidates.json", a.work/"fed-oracle.json"
    write_json(pairs,episodes)
    write_json(gold,labels)
    write_json(a.manifest, {"protocol":PROTOCOL,"role":"candidate pool only; no model predictions",
                           "eligibility_sha256":digest(a.eligibility),"script_sha256":digest(Path(__file__)),
                           "candidate_inputs_sha256":digest(pairs),"sealed_oracle_sha256":digest(gold),
                           "cases":len(episodes),"oracle_checked_views":len(episodes)*len(VIEWS),
                           "series":len({r["series"] for r in episodes}),
                           "observation_blocks":len({r["observation"] for r in episodes})})
