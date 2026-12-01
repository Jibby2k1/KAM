#!/usr/bin/env python3
"""Test source-backed qualifier filtering before the same frozen archive executor."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from itertools import chain
from pathlib import Path
import re
import sqlite3
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from audit_kam_natural_data import digest, words
from eval_kam_fed_equivalence import ORDERS, identity, read_predictions
from kam_math_kl_protocol import write_json
from prepare_kam_fed_query_resolution import VIEWS, execute, parse_cutoffs, parse_quarter
from prepare_kam_qasper_sufficiency import read
from prepare_kam_vintage_revisions import XML
from run_kam_fed_query_resolution import external, fix_catalog, lexical

PROTOCOL = "kam-ld12-fed-source-qualifiers-v1"
TYPED = {
    "NDPI": ("disposable_income", "person", "nominal"),
    "NPSAV": ("saving", "person", "nominal"),
    "RCOND": ("consumer_goods", "durable", "real"),
    "RCONND": ("consumer_goods", "nondurable", "real"),
    "RCONSHH": ("service_consumption", "households", "real"),
    "RCONSNP": ("service_consumption", "nonprofits", "real"),
    "RGF": ("government_purchases_investment", "federal", "real"),
    "RGSL": ("government_purchases_investment", "state_local", "real"),
    "RINVCHI": ("change_inventory", "private", "real"),
    "RNX": ("trade_balance", "total", "real"),
    "YNCOMPEP": ("employee_compensation", "with_supplements", "nominal"),
    "YNWS": ("employee_compensation", "wages_only", "nominal"),
    "YNOS": ("net_operating_surplus", "total", "nominal"),
    "YNOSP": ("net_operating_surplus", "private", "nominal"),
    "YNCPRFW": ("adjusted_profit", "before_tax", "nominal"),
    "YNCPRFATW": ("adjusted_profit", "after_tax", "nominal"),
    "IPT": ("industrial_production", "total", "index"),
    "IPM": ("industrial_production", "manufacturing", "index"),
    "CUT": ("capacity_utilization", "total", "percent"),
    "CUM": ("capacity_utilization", "manufacturing", "percent"),
}
FIRST_VINTAGE = {"IPT": (1962, 11), "IPM": (1962, 11), "CUT": (1983, 7), "CUM": (1979, 8)}
OMISSION = (
    r"unspecified|omitted|left (?:open|undecided)|without a choice|without (?:stating|saying|naming)|"
    r"without knowing|no choice|with no choice|left unresolved"
)
REAL = r"inflation adjusted|adjusted for inflation|constant price|prices? adjusted|\breal\b|price adjusted"
NOMINAL = r"current (?:dollars?|prices?)|nominal"


def matches(pattern, text):
    return re.search(pattern, text) is not None


def phrases(text):
    """Build supported family/scope/representation predicates without candidate scores."""
    canonical = " ".join(words(text))
    prompt = canonical.split(" rather than ", 1)[0]
    omitted = matches(OMISSION, prompt)
    basis = None
    if matches(REAL, prompt):
        basis = "real"
    if matches(NOMINAL, prompt):
        basis = "nominal"
    results = []

    def add(family, scope=None, form=basis):
        results.append((family, scope, form))

    if matches(r"disposable (?:personal )?income|after tax personal income|income available to people after personal taxes", prompt):
        add("disposable_income", "person")
    if matches(r"personal sav|(?:amount )?saved by persons", prompt) and not matches(r"rate|fraction|share", prompt):
        add("saving", "person")
    if matches(r"consumer|consum|personal|household|\bpce\b", prompt) and matches(r"goods|durables|nondurables", prompt):
        if not matches(r"long lived|short lived|durabl", prompt) and matches(r"total consumption|household consumption", prompt):
            add("consumer_goods", "unsupported_total_or_household")
        else:
            scope = None
            if not omitted:
                if matches(r"nondurab|non durable|short lived", prompt):
                    scope = "nondurable"
                elif matches(r"\bdurab|long lived", prompt) and not matches(r"whether .*durab", prompt):
                    scope = "durable"
            add("consumer_goods", scope)
    if matches(r"\bnpish\b|nonprofit|non profit", prompt) and matches(r"consum", prompt):
        add("service_consumption", "nonprofits")
    elif matches(r"services?|\bservice\b", prompt) and matches(r"household", prompt) and matches(r"consum|spending", prompt):
        add("service_consumption", "households")
    if matches(r"government|federal|subnational|public", prompt) and matches(r"investment|capital spending", prompt) and matches(r"consumption|purchases", prompt):
        scope = None if omitted else ("state_local" if matches(r"state|local|subnational", prompt)
                                      else "federal" if "federal" in prompt else None)
        add("government_purchases_investment", scope)
    if matches(r"inventor", prompt) and matches(r"change|accumulation|investment", prompt):
        add("change_inventory", "private")
    if matches(r"net export|exports? minus .*imports?|trade balance", prompt):
        add("trade_balance", "total")
    if (matches(r"employee|workers?|compensation|wages?", prompt) and matches(r"wages?|salar|compensation|pay", prompt)
            and not matches(r"on their own|excluding wages|corporate|employer contributions", prompt)):
        if omitted:
            scope = None
        elif matches(r"limited to wages|cash wage|salary and wage|wages and salaries|excluding supplements", prompt):
            scope = "wages_only"
        elif matches(r"benefits|supplements|compensation paid to employees", prompt):
            scope = "with_supplements"
        else:
            scope = None
        add("employee_compensation", scope)
    if matches(r"operating surplus", prompt) and not matches(r"gross operating surplus", prompt):
        scope = None
        if not omitted:
            if matches(r"government .*only|public enterprises only", prompt):
                scope = "government"
            elif matches(r"combined|\btotal\b|whole economy|economy wide", prompt):
                scope = "total"
            elif matches(r"\bprivate\b", prompt):
                scope = "private"
        add("net_operating_surplus", scope)
    if (matches(r"corporate|company", prompt) and matches(r"profits?|earnings|income adjusted", prompt)
            and matches(r"\biva\b|inventory valuation", prompt) and matches(r"\bcca\b|capital consumption", prompt)
            and not matches(r"without|excluding|taxes alone|including capital gains|profit margin", prompt)):
        scope = None if omitted else ("after_tax" if matches(r"after (?:corporate income )?tax|post tax|net of income taxes|after deducting", prompt)
                                      else "before_tax" if matches(r"before|pre tax", prompt) else None)
        add("adjusted_profit", scope)
    industrial_production = matches(r"industrial (?:production|output)|manufacturing (?:production|output)|factory (?:production|output)|production index|index level of production", prompt)
    capacity_utilization = matches(r"capacity (?:utilization|use|being used|in use)|capacity .*utilized|capacity .*used|(?:utilization|percent).*\bcapacity\b|percent utilization", prompt)
    if industrial_production or capacity_utilization:
        if matches(r"without seasonal|\bunadjusted\b|non seasonally adjusted|month over month|"
                   r"dollar|\bidle\b|industrial hours count|fixed at .*base across all vintages", prompt):
            return ()
        sector = None
        if matches(r"\btexas\b|mining only|utilities alone", prompt):
            sector = "unsupported"
        elif not omitted or (industrial_production and capacity_utilization):
            if matches(r"manufacturing|factor(?:y|ies)", prompt):
                sector = "manufacturing"
            elif matches(r"\btotal\b|\ball industr|overall|whole industr|aggregate|entire industrial|industry wide", prompt):
                sector = "total"
        if industrial_production:
            add("industrial_production", sector, "index")
        if capacity_utilization and not matches(r"indexed to a base year", prompt):
            add("capacity_utilization", sector, "percent")
    return tuple(results)


def typed_match(text, profiles, family_only=False):
    exact = fix_catalog(text, profiles)
    if exact:
        return exact
    observed = phrases(text)
    return tuple(sorted(code for code in profiles if any(
        TYPED[code][0] == family and
        (family_only or ((scope is None or scope == TYPED[code][1]) and
                         (form is None or form == TYPED[code][2])))
        for family, scope, form in observed)))


def comparison_policies(profiles, texts):
    return {
        "exact_title_code": {text:fix_catalog(text, profiles) for text in texts},
        "forced_lexical": {text:(min(profiles, key=lambda c:(-lexical(text,profiles[c]),c)),) for text in texts},
        "typed_family_only": {text:typed_match(text, profiles, True) for text in texts},
        "typed_qualifiers": {text:typed_match(text, profiles) for text in texts},
    }


def counts(forms, decisions):
    stats = {}
    for text, item in forms.items():
        kind = item["kind"]
        row = stats.setdefault(kind, Counter())
        gold = tuple(sorted(item["codes"]))
        predicted = tuple(sorted(decisions[text]))
        row["forms"] += 1
        row["exact_interpretation"] += gold == predicted
        row["resolved_unique"] += len(predicted) == 1
        row["correct_unique"] += len(gold) == len(predicted) == 1 and gold == predicted
        row["wrong_unique"] += len(predicted) == 1 and predicted != gold
        row["proposes_any"] += bool(predicted)
        row["abstains_from_unique"] += len(predicted) != 1
    return stats


def quarter_legacy(work):
    lock = read(work / "manifest.json")
    requests = external(work, lock, "test", "queries")
    labels = external(work, lock, "test", "gold")
    stores = external(work, lock, "test", "stores")
    profiles = read(work / "blind-encoding.json")["profiles"]["test"]
    requested = {"alias": "authored_supported", "ambiguous-alias": "underspecified", "unknown": "controlled_negative"}
    forms = {}
    for row, label in zip(requests, labels, strict=True):
        assert row["id"] == label["id"]
        if row["kind"] in requested:
            text = row["measure"]
            item = {"kind": requested[row["kind"]], "codes": label["codes"]}
            assert forms.setdefault(text, item) == item
    policies = comparison_policies(profiles, forms)
    locked = read(work / "locked-aliased-predictions.json")
    assert locked["manifest_sha256"] == digest(work / "manifest.json")
    policies["locked_lexical"] = {text:locked["decisions"]["lexical"][text] for text in forms}
    scored = {}
    for method, predictions in policies.items():
        metrics = Counter()
        for row, gold in zip(requests, labels, strict=True):
            if row["kind"] != "alias":
                continue
            text = row["measure"]
            obs = parse_quarter(row["observed"])
            days = parse_cutoffs(obs, row["available_by"])
            decisions = []
            for view in ("before", "after"):
                release = execute(stores[row["episode"]][view], predictions[text], (obs,), days)
                expected = gold["result"][view]
                decisions.append((list(release[:3])+[release[-1]] if release else None) == expected)
            metrics["supported_archive_pairs"] += 1
            metrics["exact_record_both_views"] += all(decisions)
        scored[method] = {"forms":counts(forms, predictions), "archive":metrics, "decisions":predictions}
    return {"role":"already opened diagnostic", "methods":scored}


def gdi_legacy(work, registry, frozen_summary):
    q = read(registry)
    profiles = {code:group[0] for code,group in q["series"].items()}
    forms = {text:{"kind":"authored_supported", "codes":[code]} for code,values in q["series"].items() for text in values[1:]}
    forms |= {text:{"kind":"underspecified", "codes":sites} for text, sites in q["ambiguous"].items()}
    forms |= {text:{"kind":"controlled_negative", "codes":[]} for text in q["unknown"]}
    lock, _, mirrors, direct = read_predictions(work)
    published = read(frozen_summary)
    assert published["manifest_sha256"] == digest(work / "manifest.json")
    assert published["prediction_sha256"] == digest(work / "logits.json")
    labels = read(work / "answer-key.json")
    assert lock["label_sha256"] == digest(work / "answer-key.json")
    t = published["calibration_selected_margin"]
    policies = comparison_policies(profiles, forms)
    policies["frozen_equivalence"] = {text:tuple(c for c,s in mirrors[identity("test:"+text)].items() if s>=t) for text in forms}
    for order in ORDERS:
        predictions = {text:direct[identity("test:"+text)][order] for text in forms}
        policies["frozen_catalog_"+order] = {text:(c,) if c in profiles else () for text,c in predictions.items()}
    candidates = read(work / "fed-candidates.json")
    oracle = {r["id"]:r["answers"] for r in read(work / "fed-oracle.json")}
    archive_manifest = read(work / "archive-manifest.json")
    assert archive_manifest["candidate_inputs_sha256"] == digest(work / "fed-candidates.json")
    assert archive_manifest["sealed_oracle_sha256"] == digest(work / "fed-oracle.json")
    scored = {}
    for name, predicted in policies.items():
        metrics = Counter()
        for text, item in forms.items():
            key = identity("test:"+text)
            assert item["codes"] == labels[key]["codes"] or sorted(item["codes"]) == labels[key]["codes"]
            if item["kind"] != "authored_supported":
                continue
            matched = [case for case in candidates if case["series"] == item["codes"][0]]
            assert len(matched) == labels[key]["test_addresses"]
            for case in matched:
                exact = []
                for view in VIEWS:
                    rows = [r.copy() for r in case["events"]]
                    for i, changed in case["arrival_edits"][view]:
                        rows[i][3] = changed
                    right = execute(rows, item["codes"], (case["observation"],), (case["cutoff"],))
                    assert right and right[-1] == oracle[case["id"]][view]
                    seen = execute(rows, predicted[text], (case["observation"],), (case["cutoff"],))
                    exact.append(seen == right)
                metrics["supported_archive_pairs"] += 1
                metrics["exact_record_both_views"] += all(exact[:2])
                metrics["exact_record_all_three_views"] += all(exact)
        scored[name] = {"forms":counts(forms, predicted), "archive":metrics, "decisions":predicted}
    return {"role":"already opened diagnostic", "frozen_verifier_margin":t, "methods":scored}


def month(year, date):
    assert 1 <= int(date) <= 12
    return int(year)*12+int(date)-1


def workbook(path, code, first, last):
    table = {}
    with ZipFile(path) as archive:
        strings = ["".join(x.text or "" for x in node.iter(XML+"t"))
                   for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        with archive.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ET.iterparse(sheet, events=("end",)):
                if row.tag != XML+"row":
                    continue
                values = {}
                for cell in row:
                    item = cell.findtext(XML+"v")
                    if item is not None:
                        col = re.match(r"[A-Z]+", cell.attrib["r"])[0]
                        values[col] = strings[int(item)] if cell.attrib.get("t") == "s" else item
                if values:
                    header = values["A"]
                    if header == "DATE":
                        vintages = {}
                        zero = month(*FIRST_VINTAGE[code])
                        for i,(key, name) in enumerate((p for p in values.items() if p[0]!="A")):
                            observed = re.fullmatch(code+r"(\d\d)M(\d\d?)", name)
                            assert observed
                            year, m = divmod(zero+i,12)
                            assert tuple(map(int, observed.groups())) == (year%100, m+1)
                            vintages[key] = zero+i
                    else:
                        yr, m = header.split(":")
                        obs = month(yr,m)
                        if first <= obs <= last:
                            series = {}
                            for col, v in vintages.items():
                                if not obs < v <= obs+8:
                                    continue
                                try:
                                    value = Decimal(values.get(col,""))
                                except InvalidOperation:
                                    continue
                                if value.is_finite():
                                    series[v] = str(value.normalize())
                            assert obs not in table
                            table[obs] = series
                row.clear()
    assert list(table) == list(range(first,last+1))
    return table


def freeze_archive(fresh, old_registry, gdi_registry, source, output):
    panel = read(fresh)
    assert set(panel["series"]) == set(FIRST_VINTAGE)
    old = read(old_registry)
    old_cohorts = [old[phase] for phase in ("fit","calibration","test")] + [read(gdi_registry)]
    assert set(panel["series"]).isdisjoint(chain.from_iterable(r["series"] for r in old_cohorts))
    old_words = set()
    for cohort in old_cohorts:
        for text in chain(cohort["series"], *cohort["series"].values(), cohort["unknown"], cohort["ambiguous"]):
            old_words.add(" ".join(words(text)))
    fresh_words = chain(*(r["supported"] for r in panel["series"].values()), *panel["controlled_negative"].values(),
                        (r["publisher_title"] for r in panel["series"].values()), panel["series"], panel["underspecified"])
    assert old_words.isdisjoint(" ".join(words(text)) for text in fresh_words)
    first,last = (month(*panel["archive_window"][name].split("-")) for name in ("first_observation_month","last_observation_month"))
    books = {code:source/(code.lower()+".xlsx") for code in panel["series"]}
    by_code = {code:workbook(book,code,first,last) for code,book in books.items()}
    rows = []
    for code, table in by_code.items():
        for obs, timeline in table.items():
            ordered = sorted(timeline.items())
            revised = next((q for old,q in zip(ordered,ordered[1:]) if Decimal(q[1])!=Decimal(old[1])), None)
            if revised is None:
                continue
            cutoff, val = revised
            active = sorted([c,o,v,v,p] for c, data in by_code.items() for o, dates in data.items()
                            if o == obs for v,p in dates.items() if v<=cutoff)
            target = next(i for i,r in enumerate(active) if r[:3]==[code,obs,cutoff])
            assert active[target][-1] == val
            before = [r.copy() for r in active]
            before[target][3] = cutoff+1
            rows.append({"series":code, "observation":obs, "cutoff":cutoff, "before":before, "after":active})
    write_json(output, {
        "protocol": PROTOCOL+"-archive", "forms_sha256":digest(fresh), "value_source": "Philadelphia Fed workbooks",
        "prior_cohort_series_and_normalized_forms_disjoint": True,
        "workbooks": {code:{"url":panel["series"][code]["workbook"],"sha256":digest(path)} for code,path in books.items()},
        "vintage_clock_unit":"month", "arrival_intervention":"delay the first changed snapshot by one controlled month",
        "episodes":rows,
    })


def fresh_industrial(fresh, frozen_archive):
    p, archive = read(fresh), read(frozen_archive)
    assert archive["forms_sha256"] == digest(fresh)
    profiles = {code:info["publisher_title"] for code,info in p["series"].items()}
    forms = {title:{"kind":"publisher_title","codes":[code]} for code,title in profiles.items()}
    forms |= {code:{"kind":"series_code","codes":[code]} for code in profiles}
    forms |= {text:{"kind":"authored_supported","codes":[code]} for code, info in p["series"].items()
              for text in info["supported"]}
    forms |= {text:{"kind":"controlled_negative","codes":[],"axis":axis} for axis, texts in p["controlled_negative"].items() for text in texts}
    forms |= {text:{"kind":"underspecified","codes":codes} for text,codes in p["underspecified"].items()}
    assert len(forms) == len(set(" ".join(words(text)) for text in forms))
    policies = comparison_policies(profiles, forms)
    validation = Counter()
    with sqlite3.connect(":memory:") as sql:
        sql.execute("CREATE TABLE releases(code TEXT, obs INT, vintage INT, arrival INT, value TEXT)")
        for row in archive["episodes"]:
            for stage in ("before","after"):
                sql.execute("DELETE FROM releases")
                sql.executemany("INSERT INTO releases VALUES (?,?,?,?,?)", row[stage])
                code,obs,cut = (row[k] for k in ("series","observation","cutoff"))
                checks = [(candidate,) for candidate in profiles] + [tuple(profiles), ()]
                for choices in checks:
                    gold = execute(row[stage], choices, (obs,), (cut,))
                    exact = []
                    for candidate in choices:
                        answer = sql.execute("SELECT * FROM releases WHERE code=? AND obs=? AND vintage<=? AND arrival<=? "
                                             "ORDER BY vintage DESC LIMIT 1", (candidate,obs,cut,cut)).fetchone()
                        exact.append(list(answer) if answer else None)
                    independent = exact[0] if exact and all(record==exact[0] for record in exact) else None
                    assert gold == independent
                    validation["verified_choice_view_lookups"] += 1

    output = {}
    for method, predicted in policies.items():
        metrics = Counter()
        for row in archive["episodes"]:
            code,obs,cut = (row[k] for k in ("series","observation","cutoff"))
            answers = [execute(row[k], (code,), (obs,), (cut,)) for k in ("before","after")]
            assert answers[0] and answers[1] and Decimal(answers[0][-1]) != Decimal(answers[1][-1])
            for text in p["series"][code]["supported"]:
                metrics["authored_archive_pairs"] += 1
                release = [execute(row[k], predicted[text], (obs,), (cut,)) for k in ("before","after")]
                metrics["exact_record_both_views"] += release == answers
        output[method] = {"forms":counts(forms,predicted), "archive":metrics, "decisions":predicted}
    return {"role":p["role"], "archive_role":p["archive_window"]["role"],
            "addresses_by_series":Counter(a["series"] for a in archive["episodes"]),
            "validation":validation, "methods":output}


def summarize(fresh, archive, old, gdi, gdi_summary, old_registry, gdi_registry, output):
    write_json(output, {
        "protocol":PROTOCOL,"source_sha256":digest(Path(__file__)), "forms_sha256":digest(fresh),
        "fresh_archive_sha256":digest(archive), "opened_catalog_manifest_sha256":digest(old/"manifest.json"),
        "opened_verifier_manifest_sha256":digest(gdi/"manifest.json"), "opened_verifier_logits_sha256":digest(gdi/"logits.json"),
        "older_registry_sha256":digest(old_registry), "gdi_registry_sha256":digest(gdi_registry),
        "opened_quarterly":quarter_legacy(old),
        "opened_gdi":gdi_legacy(gdi,gdi_registry,gdi_summary),
        "fresh_industrial":fresh_industrial(fresh, archive),
        "counts_unit":"distinct authored or publisher forms. Archive pairs repeat wording at different dates.",
        "family_ablation":"use the same parser and discard scope and representation constraints after detecting its candidate family",
        "legacy_catalog_interpretation_limit":"the reader reports categories and single codes. Multiple interpretations arrive without constituent codes.",
        "interpretation_limit":"the rule-based language mapping is audited with authored wording within an explicit closed catalog",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fresh", "summary"))
    for name in ("fresh","archive","source","old","gdi","gdi_summary","old_registry","gdi_registry","output"):
        parser.add_argument("--"+name.replace("_","-"), type=Path)
    a = parser.parse_args()
    if a.phase == "freeze":
        freeze_archive(a.fresh, a.old_registry, a.gdi_registry, a.source, a.archive)
    elif a.phase == "fresh":
        write_json(a.output, fresh_industrial(a.fresh, a.archive))
    else:
        summarize(a.fresh, a.archive, a.old, a.gdi, a.gdi_summary, a.old_registry, a.gdi_registry, a.output)
