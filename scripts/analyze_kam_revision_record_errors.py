#!/usr/bin/env python3
"""Break development row-label errors down by archive field."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from audit_kam_natural_data import digest
from eval_kam_revision_record_labels import PROTOCOL, validate
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


def analyze(work, output):
    manifest, spec = validate(work)
    pred, inp = work/"revision-record-labels-predictions.json", work/"revision-record-labels-inputs.json"
    outcome = read(pred)
    assert outcome["protocol"] == PROTOCOL and outcome["manifest_sha256"] == digest(manifest)
    assert digest(inp)==spec["prompts_sha256"] and len(outcome["scores"])==spec["rows"]
    fields = ("id","policy","view","rendering")
    prompts = {tuple(row[k] for k in fields):row for row in read(inp)}
    findings = defaultdict(Counter)
    for row in outcome["scores"]:
        key = tuple(row[k] for k in fields)
        case, policy, view, rendering = key
        if view=="shared":
            continue
        _, country, year, month = case.rsplit("-",3)
        observed = f"{year}-{month}"
        lines = prompts[key]["text"].split("\n\n",1)[0].splitlines()[2:]
        records = {}
        for text in lines:
            tag, c, obs, pub, value = text.split(" | ")
            records[int(tag)] = (c,obs,pub,Decimal(value))
        assert row["label"] in prompts[key]["allowed"]
        compatible = [(v[2],lab) for lab,v in records.items() if v[:2]==(country,observed)]
        _, correct = max(compatible)
        selected = row["label"]
        report = findings[f"{policy}:{rendering}:{view}"]
        report["cases"] += 1
        if selected==0:
            report["false_null"] += 1
            continue
        chosen = records[selected]
        if selected==correct:
            report["dated_record_correct"] += 1
        elif chosen[:2] == (country,observed):
            report["stale_same_address"] += 1
        elif chosen[0] == country:
            report["wrong_observation"] += 1
        elif chosen[1] == observed:
            report["wrong_country_same_observation"] += 1
        else:
            report["wrong_country_and_observation"] += 1
        report["chosen_record_has_latest_date_in_display"] += chosen[2] == max(r[2] for r in records.values())
        report["right_value_wrong_record"] += selected != correct and chosen[-1] == records[correct][-1]
    assert all(x["cases"]==spec["pairs"] for x in findings.values())
    write_json(output,{
        "protocol":"kam-ld12-revision-record-error-analysis-v1","manifest_sha256":digest(manifest),
        "private_predictions_sha256":digest(pred),"script_sha256":digest(Path(__file__)),"findings":dict(findings),
        "development_only":True,
    })


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    analyze(a.work,a.output)
