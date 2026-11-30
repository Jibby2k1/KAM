#!/usr/bin/env python3
"""Separate a date's anchor from the operative clock on reserved archive addresses."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_mathlib_clock_routing import (
    CLOCKS, DEVICE, EXPLANATION, RUNS, encode, execute, literal_route, resolve_date, strict_choices,
)
from eval_kam_longbench_multifield import document_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-mathlib-heldout-clock-isolation-v1"
ANCHORS = ("absolute", "source-anchor", "release-anchor")
ORDER = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
CLOCK_NAMES = ("the time the change entered the repository's source history",
               "the time the maintainers published the edition for ordinary users")
WORDING = (
    (
        "Reproduce the written declaration a maintainer could already inspect in the checked-in tree at that instant.",
        "Reproduce the written declaration from the downloadable edition an ordinary user could get at that instant.",
        "Find the written declaration that was available at that instant. The ticket never says what availability meant.",
    ),
    (
        "Use the point when the commit arrived in project history. A later announcement does not change eligibility.",
        "Use the edition's public distribution time. It is eligible only once maintainers made it available for users.",
        "The commit date and the public distribution date are both under discussion, and nobody selected one of them.",
    ),
    (
        "I need the version already recorded in the version-control history by that point, before any packaging step.",
        "I need the version already available through the maintainers' distribution channel by that point.",
        "Assess which version was already present by that point. The request leaves open both history and distribution.",
    ),
    (
        "The release was discussed in another ticket. For this answer, use the state already checked into the project repository.",
        "The commit was discussed in another ticket. Here use what had already shipped for users to obtain.",
        "One team recorded what was checked in and a second recorded what had shipped. Neither timestamp was designated as controlling.",
    ),
)
RULES = ("absolute", "source-anchor", "release-anchor", "isolated", "binary")


def statements(case):
    delta = case["release_gap_seconds"] - 60 * case["relative_minutes"]
    return (
        case["cutoff"],
        f"{case['relative_minutes']} min after the recorded source commit of {case['newer']}",
        f"{delta} sec before the recorded public release of {case['newer']}",
    )


def expressions(case, phrase, notes, dates, codec):
    def categorical(detail):
        panels = []
        for order in ORDER:
            labels = "\n".join(f"{letter}. {EXPLANATION[CLOCKS[i]]}" for letter,i in zip("ABC",order,strict=True))
            prompt = ("Classify the visibility clock in the operative request. The as-of expression can refer "
                      "to another clock to describe an instant. Ignore the ticket note. Respond with one option letter.\n\n"
                      f"{detail}\n\n{labels}\n\nChoice:")
            panels.append(encode(codec, prompt))
        return panels

    info = [f"Address: {case['module']}.{case['name']}\nOperative request: {phrase}\nAs-of expression: {v}\nTicket note: {notes}"
            for v in dates]
    descriptions = [categorical(part) for part in (*info, f"Operative request: {phrase}")]
    for clock in CLOCK_NAMES:
        binary_prompts = []
        for options in (("Yes", "No"), ("No", "Yes")):
            menu = f"A. {options[0]}\nB. {options[1]}"
            body = ("Decide whether the operative request explicitly selects the following as the sole rule for "
                    "which edition is eligible. If the choice of rule is left open or it explicitly selects "
                    "another rule, respond No. Respond with only the letter.\n\n"
                    f"Rule being tested: {clock}.\nOperative request: {phrase}\n\n{menu}\n\nChoice:")
            binary_prompts.append(encode(codec, body))
        descriptions.append(binary_prompts)
    return descriptions


def freeze(work, source, prior, model):
    from prepare_kam_long_sparse import load_locked_tokenizer

    raw = source / "mathlib-clock-inputs.json"
    archived = source / "mathlib-clock-manifest.json"
    old = prior / "clock-routing-manifest.json"
    previous = read(old)
    assert previous["archival_manifest_sha256"] == digest(archived) and read(archived)["input_sha256"] == digest(raw)
    reserved = {r["id"] for r in previous["cases"]}
    assert len(reserved) == 84
    cases = defaultdict(list)
    for row in read(raw):
        if row["id"] not in reserved:
            cases[row["newer"]].append(row)
    assert len(cases) == 7 and all(len(group) == 4 for group in cases.values())
    codec, pin = load_locked_tokenizer(model)
    assert previous["tokenizer_sha256"] == digest(pin)
    public, payload = [], []
    registry = previous["registry"]
    for era, (_, members) in enumerate(sorted(cases.items())):
        for i, case in enumerate(sorted(members, key=lambda r: stable(PROTOCOL+r["id"]))):
            ident = case["id"]
            family = (era+i) % len(WORDING)
            dates = statements(case)
            assert all(resolve_date(x, registry) == datetime.fromisoformat(dates[0]) for x in dates)
            target = [execute(case, dates[0], registry, label) for label in CLOCKS]
            assert target[:2] == [case["clock_targets"][clock] for clock in CLOCKS[:2]]
            assert None not in target[:2] and target[0] != target[1] and target[2] is None
            assert all([execute(case, date, registry, label) for label in CLOCKS] == target for date in dates)
            note = "An unrelated issue mentions a release and a merge from the previous year."
            material = [expressions(case, phrase, note, dates, codec) for phrase in WORDING[family]]
            payload.append({"id": ident, "rows": material})
            public.append({"id": ident, "family": family, "era": case["newer"], "edited_ids": target,
                           "literal_routes": [CLOCKS.index(literal_route(s)) for s in WORDING[family]],
                           "digest": keyed(material)})
    assert Counter(r["family"] for r in public) == {i: 7 for i in range(len(WORDING))}
    material = work / "clock-isolation-inputs.json"
    write_json(material, payload)
    write_json(work / "clock-isolation-manifest.json",
               {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "archival_sha256": digest(archived),
                "prior_manifest_sha256": digest(old), "input_sha256": digest(material),
                "tokenizer_sha256": digest(pin), "anchors": ANCHORS, "orders": ORDER, "cases": public})


def compute(work, model_root, pins, index):
    import torch

    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits, pad

    assert torch.cuda.get_device_name() == DEVICE
    spec_path = work / "clock-isolation-manifest.json"
    inputs = work / "clock-isolation-inputs.json"
    spec = read(spec_path)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    assert spec["input_sha256"] == digest(inputs) and spec["tokenizer_sha256"] == digest(model_root / "model" / "tokenizer.json")
    seed, recipe, arm = RUNS[index]
    model, codec, stack, receipt = load_checkpoint(model_root, seed, recipe, arm)
    manifest = read(pins)
    lock = manifest["checkpoint_lock"].get(f"{seed}-{arm}")
    assert receipt["adapter_sha256"] == (lock["checkpoint_sha256"] if lock else None)
    letters = [codec.encode(x,add_special_tokens=False) for x in "ABC"]
    assert all(len(x)==1 for x in letters) and len({x[0] for x in letters})==3
    basis = model.lm_head.weight.index_select(0,torch.tensor([x[0] for x in letters],device="cuda"))
    payload = read(inputs)
    plan, raw = [], []
    for i, (row, pin) in enumerate(zip(payload,spec["cases"],strict=True)):
        assert row["id"] == pin["id"] and keyed(row["rows"]) == pin["digest"]
        assert len(row["rows"]) == len(CLOCKS)
        raw.append(np.full((3,16,3),np.nan))
        for clock, layouts in enumerate(row["rows"]):
            assert list(map(len,layouts)) == [3,3,3,3,2,2]
            plan.extend((i,clock,j,tokens) for j,tokens in enumerate(t for x in layouts for t in x))
    plan.sort(key=lambda r:(len(r[-1]),r[0],r[1],r[2]))
    seconds = 0
    for i in range(0,len(plan),12):
        group = plan[i:i+12]
        x, mask = pad([r[-1] for r in group],codec.pad_token_id)
        if i == 0:
            next_logits(model,stack,x,mask,projection=basis)
        torch.cuda.synchronize()
        start = perf_counter()
        values = next_logits(model,stack,x,mask,projection=basis)[0].tolist()
        seconds += perf_counter()-start
        for (row,clock,j,_),scores in zip(group,values,strict=True):
            raw[row][clock,j] = scores
    assert all(np.isfinite(r).all() for r in raw)
    write_json(work / f"clock-isolation-reader-{index}.json",
               {"protocol": PROTOCOL, "manifest_sha256": digest(spec_path), "source_sha256": spec["source_sha256"],
                "seed": seed, "arm": arm, "checkpoint_sha256": receipt["adapter_sha256"],
                "index": index, "gpu": DEVICE, "presentations": len(plan), "seconds": seconds,
                "cases": [{"id": r["id"],"logits": values.tolist()} for r,values in zip(payload,raw,strict=True)]})


def decode(raw):
    assert raw.shape[-2:] == (16,3)
    result = {}
    for i,name in enumerate(RULES[:4]):
        scores = raw[..., i*3:i*3+3, :]
        aligned = np.stack([scores[..., row, np.argsort(order)] for row,order in enumerate(ORDER)],axis=-2)
        result[name] = strict_choices(aligned.mean(axis=-2))
    forward = raw[..., 12::2, 0] - raw[..., 12::2, 1]
    reverse = raw[..., 13::2, 1] - raw[..., 13::2, 0]
    positive = ((forward + reverse) > 0)
    source, release = positive[..., 0], positive[..., 1]
    result["binary"] = np.where(source == release,2,np.where(source,0,1))
    return result


def result_stats(choices):
    accuracy = choices == np.arange(3)
    return {"paired": float(accuracy[:,:,:2].all(axis=-1).mean()), "ambiguity": float(accuracy[:,:,2].mean()),
            "which_clock": accuracy.mean(axis=(0,1)).tolist(), "ties": int((choices < 0).sum())}


def summarize(work, output):
    lock = work / "clock-isolation-manifest.json"
    spec = read(lock)
    assert spec["source_sha256"] == digest(Path(__file__))
    cases = spec["cases"]
    groups = np.array([r["id"] for r in cases])
    fences = {lock.stem: digest(lock)}
    all_arms = defaultdict(list)
    timing = defaultdict(list)
    for idx,(seed,_,arm) in enumerate(RUNS):
        path = work / f"clock-isolation-reader-{idx}.json"
        output_row = read(path)
        assert (output_row["seed"],output_row["arm"],output_row["index"],output_row["gpu"])==(seed,arm,idx,DEVICE)
        assert output_row["manifest_sha256"] == digest(lock) and output_row["source_sha256"] == spec["source_sha256"]
        assert [r["id"] for r in output_row["cases"]]==list(groups)
        base = np.asarray([r["logits"] for r in output_row["cases"]])
        assert base.shape == (len(cases),3,16,3) and np.isfinite(base).all()
        all_arms[arm].append(decode(base))
        timing[arm].append(output_row["seconds"]*1000/output_row["presentations"])
        fences[path.stem] = digest(path)
    report = {}
    for arm,rows in all_arms.items():
        cells = {key:np.stack([r[key] for r in rows]) for key in RULES}
        def both(arr):
            return (arr[:,:,:2] == np.arange(2)).all(axis=-1).astype(float)
        edition = document_ci(both(cells["binary"])-both(cells["absolute"]),groups)
        ambiguity = document_ci((cells["binary"][:,:,2]==2).astype(float)-(cells["absolute"][:,:,2]==2),groups)
        report[arm] = {"outcomes": {key:result_stats(a) for key,a in cells.items()},
                       "anchor_disagreement": float((cells["source-anchor"] != cells["release-anchor"]).mean()),
                       "anchor_disagreement_on_ambiguity": float((cells["source-anchor"][:,:,2] != cells["release-anchor"][:,:,2]).mean()),
                       "edition_delta_binary_vs_canonical": edition, "abstention_delta_binary_vs_canonical": ambiguity,
                       "time_per_presentation_ms": timing[arm],
                       "gate": float((cells["binary"][:,:,2]==2).mean()) >= .6 and edition["ci95_document"][0] > -.05}
    write_json(output,{"protocol": PROTOCOL,"cohort": len(cases),"raw_sha256": fences,"results": report,
                      "literal": result_stats(np.asarray([[r["literal_routes"] for r in cases]])),
                      "oracle": result_stats(np.tile(np.arange(3),(1,len(cases),1)))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage",required=True)
    for stage, fields in (("freeze",("work","source","prior","model")),("run",("work","model","pins")),
                          ("summary",("work","output"))):
        command = sub.add_parser(stage)
        for field in fields:
            command.add_argument(field,type=Path)
        if stage=="run":
            command.add_argument("index",type=int,choices=range(len(RUNS)))
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze(args.work,args.source,args.prior,args.model)
    elif args.stage=="run":
        compute(args.work,args.model,args.pins,args.index)
    else:
        summarize(args.work,args.output)
