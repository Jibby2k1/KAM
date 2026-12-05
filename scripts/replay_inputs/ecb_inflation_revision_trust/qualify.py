"""Audit ECB rolling-horizon revisions without constructing factual labels."""
import argparse
import calendar
import csv
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import io
import json
from math import comb
from pathlib import Path
from zipfile import ZipFile

ONE = "M_YEAR_1_AHEAD"
TWO = "M_YEAR_2_AHEAD"
YEARS = {"train": range(2003, 2012), "dev": range(2014, 2019), "test": range(2021, 2026)}
SERIES = "RTD.M.S0.N.P_C_OV.A"
MONTHS = {name: num for num, name in enumerate(calendar.month_abbr) if num}


def round_index(value):
    year, quarter = value.split("Q")
    assert quarter in ("1", "2", "3", "4"), value
    return 4 * int(year) + int(quarter) - 1


def survey(root):
    with ZipFile(root / "microdata.zip") as archive:
        with io.TextIOWrapper(archive.open("0_Round_dates.csv"), encoding="utf-8-sig") as raw:
            rounds = {}
            for row in csv.DictReader(raw):
                origin = round_index(row["ref_round"])
                start = date.fromisoformat(row["start_date"])
                close = date.fromisoformat(row["end_date"])
                assert origin not in rounds and start <= close, origin
                rounds[origin] = (start, close)
        ordered = [rounds[k] for k in sorted(rounds)]
        assert all(a[1] < b[0] for a, b in zip(ordered, ordered[1:])), "overlapping rounds"
        points = {}
        with io.TextIOWrapper(archive.open("1_HICP.csv"), encoding="utf-8-sig") as raw:
            for row in csv.DictReader(raw):
                horizon = row["target_period_type"]
                if (row["fct_topic"] != "HICP" or row["table_name"] != "Point"
                    or horizon not in (ONE, TWO) or row["value"] in ("", "NA")
                    or row["forecaster_id"] == "AGG"):
                    continue
                raw_month = row["target_period"]
                month = date(int(raw_month[:4]), MONTHS[raw_month[4:]], 1)
                origin = round_index(row["ref_round"])
                source = row["forecaster_id"]
                key = (origin, month, source, horizon)
                value = Decimal(row["value"])
                assert value.is_finite() and key not in points and source.isdigit(), "invalid point"
                assert origin in rounds, "missing round"
                points[key] = value
    return rounds, points


def first_outcomes(path):
    by_month = defaultdict(dict)
    with path.open(newline="") as raw:
        for row in csv.DictReader(raw):
            assert (row["KEY"], row["ACTION"], row["UNIT"]) == (SERIES, "Replace", "PCCH"), "RTD schema"
            if not row["OBS_VALUE"]:
                continue
            month = date.fromisoformat(row["TIME_PERIOD"] + "-01")
            stamp = datetime.fromisoformat(row["VALID_FROM"].replace("Z", "+00:00"))
            value = Decimal(row["OBS_VALUE"])
            assert stamp.utcoffset() == timedelta(0) and stamp not in by_month[month], "RTD timestamp"
            assert value.is_finite(), "RTD value"
            by_month[month][stamp] = value
    result = {}
    for month, values in by_month.items():
        first = min(values)
        end = month.replace(day=calendar.monthrange(month.year, month.month)[1])
        if end < first.date() <= end + timedelta(days=90):
            result[month] = (first.date(), values[first])
    return result


def intake(root):
    rounds, points = survey(root)
    outcomes = first_outcomes(root / "hicp-rtd.csv")
    records, revisions = defaultdict(dict), []
    for (origin, month, source, horizon), value in sorted(points.items()):
        if horizon != ONE or month not in outcomes or rounds[origin][1] >= month:
            continue
        assert month not in records[source], f"multiple one-year audit emissions for {month}"
        records[source][month] = (outcomes[month][0], origin, value)
        previous_origin = origin - 4
        old = points.get((previous_origin, month, source, TWO))
        if old is not None and rounds[previous_origin][1] < rounds[origin][0]:
            revisions.append((origin, month, source, old, value))
    return rounds, outcomes, records, revisions


def available_history(records, rounds, source, origin):
    decision = rounds[origin][0]
    return sorted(((released, month, audit_origin, value)
                   for month, (released, audit_origin, value) in records[source].items()
                   if released < decision and rounds[audit_origin][1] < decision),
                  reverse=True)[:8]


def in_role(fold, role, source):
    b = sha256(("ECB-SPF-HICP-REVISIONS-v1:" + source).encode()).digest()[0] % 4
    team = (fold + 1) % 4
    return b == fold if role == "test" else b == team if role == "dev" else b not in (fold, team)


def qualify(root):
    rounds, outcomes, records, revisions = intake(root)
    folds = []
    for fold in range(4):
        report, prior_labels, prior_sources = {}, None, set()
        for role, years in YEARS.items():
            groups = defaultdict(list)
            for origin, month, source, *_ in revisions:
                if month.year in years and in_role(fold, role, source):
                    groups[origin, month].append(source)
            pairs = supported_pairs = 0
            months, supported_months, sources, decisions = set(), set(), set(), []
            for (origin, month), members in sorted(groups.items()):
                if len(members) < 2:
                    continue
                months.add(month)
                sources.update(members)
                decisions.append(rounds[origin][0])
                pairs += comb(len(members), 2)
                supported = sum(len(available_history(records, rounds, s, origin)) >= 2 for s in members)
                if supported >= 2:
                    supported_pairs += comb(supported, 2)
                    supported_months.add(month)
            assert months, f"no eligible months {fold} {role}"
            first_decision = min(decisions)
            label_end = max(outcomes[m][0] for m in months)
            assert prior_labels is None or prior_labels < first_decision, f"label-time overlap {fold} {role}"
            assert not prior_sources.intersection(sources), f"source overlap {fold} {role}"
            prior_labels = label_end
            prior_sources.update(sources)
            report[role] = dict(
                pairs=pairs, months=len(months), sources=len(sources), with_audit_pairs=supported_pairs,
                with_audit_months=len(supported_months), first_decision=str(first_decision),
                last_label=str(label_end), pass_gate=len(months)>=12 and len(sources)>=8 and len(supported_months)>=8,
            )
        folds.append(report)
    return dict(rounds=len(rounds), eligible_outcome_months=len(outcomes), eligible_revisions=len(revisions),
                folds=folds, pass_gate=all(x["pass_gate"] for f in folds for x in f.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(qualify(args.root), sort_keys=True, indent=2) + "\n")
