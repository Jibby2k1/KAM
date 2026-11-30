#!/usr/bin/env python3
"""Separate wording interpretation from exact archive eligibility on a paired fixture."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_scifact_verification import DEVICE, RUNS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-mathlib-clock-routing-v1"
CLOCKS = ("commit", "published", "ambiguous")
SURFACES = ("absolute", "relative")
ORDERS = (False, True)
DESIGN = tuple(product(SURFACES, CLOCKS, ORDERS))
DIRECT_LABELS = "ABCDEFGHIJKLMNOPQ"
ROUTE_LABELS = "ABC"
BATCH = 12
CAP = 4096
VERSION = r"v\d+\.\d+\.\d+"
RELATIVE = re.compile(rf"(\d+) (min|sec) (before|after) the recorded (source commit|public release) of ({VERSION})")
ABSOLUTE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
WORDING = (
    ("Use the version whose source commit had happened by then.",
     "Use the version whose public release had happened by then.",
     "The source commit and the public release are both mentioned as possible standards. The requester gave neither priority."),
    ("I want what was already present in the repository tree at that instant.",
     "I want what an ordinary user could already get from the maintainers at that instant.",
     "I need the edition that was already available then. Nobody recorded what available was supposed to mean."),
    ("Ask when the maintainers could see the change in the Git history, even before users could get it.",
     "Ask when users could obtain the announced edition, even if the Git tree changed earlier.",
     "One reviewer asks what the Git history contained while another asks what ordinary users could get. Which standard governs was left open."),
    ("Work from the repository state at that moment, regardless of the release announcement.",
     "Work from the announced downloadable edition at that moment, regardless of the source commit.",
     "Both repo history and the maintainers' announcements seem relevant. The request does not say which visibility rule to apply."),
)
EXPLANATION = {
    "commit": "The operative wording refers to the source entering Git history.",
    "published": "The operative wording refers to the maintainers making the edition publicly available.",
    "ambiguous": "The operative wording gives no single clock.",
}


def resolve_date(expression, registry):
    if ABSOLUTE.fullmatch(expression):
        return datetime.fromisoformat(expression).astimezone(timezone.utc)
    match = RELATIVE.fullmatch(expression)
    if match is None:
        raise ValueError(f"unsupported as-of expression {expression!r}")
    amount, unit, direction, anchor, version = match.groups()
    clock = "commit" if anchor == "source commit" else "published"
    seconds = int(amount) * (60 if unit == "min" else 1)
    return datetime.fromisoformat(registry[version][clock]) + timedelta(
        seconds=seconds if direction == "after" else -seconds,
    )


def exact_choice(case, boundary, clock):
    exact = [
        (datetime.fromisoformat(row[clock]), row["id"])
        for row in case["records"]
        if (row["module"], row["name"]) == (case["module"], case["name"])
    ]
    eligible = [row for row in exact if row[0] <= boundary]
    if not eligible:
        return None
    times = sorted(eligible, reverse=True)
    if len(times) > 1 and times[0][0] == times[1][0]:
        raise ValueError("tied eligible timestamps")
    return times[0][1]


def execute(case, expression, registry, clock):
    boundary = resolve_date(expression, registry)
    if clock != "ambiguous":
        return exact_choice(case, boundary, clock)
    git = exact_choice(case, boundary, "commit")
    public = exact_choice(case, boundary, "published")
    return git if git == public else None


def literal_route(operative):
    git = bool(re.search(r"\b(?:commit|repository|git)\b", operative, re.I))
    public = bool(re.search(r"\b(?:release|publication|announced)\b", operative, re.I))
    if git == public:
        return "ambiguous"
    return "commit" if git else "published"


def request(case, family, clock, surface):
    wording = WORDING[family][CLOCKS.index(clock)]
    if surface == "absolute":
        expression = case["cutoff"]
    elif family % 2 == 0:
        expression = f"{case['relative_minutes']} min after the recorded source commit of {case['newer']}"
    else:
        seconds = case["release_gap_seconds"] - 60 * case["relative_minutes"]
        expression = f"{seconds} sec before the recorded public release of {case['newer']}"
    review_date = case["cutoff"].replace("2026", "2025", 1)
    note_clock = "public release" if int(case["id"],16) % 2 else "source commit"
    note = f"An unrelated {note_clock} review was filed on {review_date}."
    return wording, expression, note


def encode(codec, body):
    prompt = codec.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
    )
    tokens = codec.encode(prompt, add_special_tokens=False, verbose=False)
    assert len(tokens) <= CAP, len(tokens)
    return tokens


def prompts(case, family, codec, surface, clock, reverse):
    wording, expression, note = request(case, family, clock, surface)
    row_order = case["records"][::-1] if reverse else case["records"]
    router_order = CLOCKS[::-1] if reverse else CLOCKS
    ticket = (f"Address: {case['module']}.{case['name']}\n"
              f"Operative request: {wording}\nAs-of expression: {expression}\nTicket note: {note}")
    route_text = "\n".join(
        f"{label}. {EXPLANATION[value]}"
        for label, value in zip(ROUTE_LABELS, router_order, strict=True)
    )
    router = ("Classify the visibility clock in the operative request. The as-of expression can refer to "
              "another clock to describe an instant. Ignore the ticket note. Respond with one option letter.\n\n"
              f"{ticket}\n\n{route_text}\n\nChoice:")
    archive = "\n\n".join(
        f"{label} | {row['module']} | {row['name']} | {row['version']}\n"
        f"Source commit {row['commit']} | Public release {row['published']}\n"
        f"Written header {row['name']} {row['statement']}"
        for label, row in zip(DIRECT_LABELS[:16], row_order, strict=True)
    )
    direct = ("Pick the latest eligible written header at the exact declaration address. Use the clock "
              "the operative request specifies. The as-of expression describes an instant and can use a "
              "different clock. Ignore the ticket note. If the wording leaves two plausible clocks that "
              "give different editions, or no eligible edition is available, choose Q. Reply with only "
              f"its letter.\n\n{ticket}\n\n{archive}\n\nQ | Abstain\n\nChoice:")
    return encode(codec, router), encode(codec, direct)


def freeze(source, work, root):
    from prepare_kam_long_sparse import load_locked_tokenizer

    raw = source / "mathlib-clock-inputs.json"
    source_manifest = source / "mathlib-clock-manifest.json"
    pin = read(source_manifest)
    assert digest(raw) == pin["input_sha256"]
    cases = read(raw)
    assert [row["id"] for row in cases] == [row["id"] for row in pin["cases"]]
    registry = {}
    for case in cases:
        for row in case["records"]:
            times = {clock: row[clock] for clock in CLOCKS[:2]}
            assert registry.setdefault(row["version"], times) == times
    codec, tokenizer_path = load_locked_tokenizer(root)
    cohorts = defaultdict(list)
    for case in cases:
        cohorts[case["newer"]].append(case)
    frozen, entries = [], []
    for era, members in sorted(cohorts.items()):
        assert len(members) == 16
        members.sort(key=lambda row: stable(PROTOCOL + row["id"]))
        for index, case in enumerate(members[:12]):
            family = index % len(WORDING)
            ids = [row["id"] for row in case["records"]] + [None]
            maps, literal, oracle = {}, {}, {}
            for surface in SURFACES:
                for clock in CLOCKS:
                    wording, expression, _ = request(case, family, clock, surface)
                    assert resolve_date(expression, registry) == datetime.fromisoformat(case["cutoff"])
                    oracle[surface,clock] = ids.index(execute(case, expression, registry, clock))
                    if clock == "ambiguous":
                        assert oracle[surface,clock] == 16
                    else:
                        assert ids[oracle[surface,clock]] == case["clock_targets"][clock]
                    literal[surface,clock] = ids.index(execute(case, expression, registry, literal_route(wording)))
                    maps[surface,clock] = [ids.index(execute(case, expression, registry, v)) for v in CLOCKS]
            row = {"id":case["id"],"era":era,"wording_family":family,
                   "targets":[oracle[s,c] for s,c in product(SURFACES,CLOCKS)],
                   "literal":[literal[s,c] for s,c in product(SURFACES,CLOCKS)],
                   "route_to_edition":[maps[s,c] for s,c in product(SURFACES,CLOCKS)],
                   "candidate_ids":ids}
            frozen.append(row)
            entries.append({"id":case["id"],"presentations":[prompts(case,family,codec,*item) for item in DESIGN]})
    assert len(frozen) == 84 and Counter(row["wording_family"] for row in frozen) == {i:21 for i in range(4)}
    tokens = work / "clock-routing-tokens.json"
    write_json(tokens, entries)
    write_json(work / "clock-routing-manifest.json", {
        "protocol":PROTOCOL,"tokens_sha256":digest(tokens),"tokenizer_sha256":digest(tokenizer_path),
        "archival_manifest_sha256":digest(source_manifest),"source_sha256":digest(Path(__file__)),
        "registry":registry,"layout":DESIGN,"cases":frozen,
        "range_tokens":[[min(len(p[k]) for t in entries for p in t["presentations"]),
                         max(len(p[k]) for t in entries for p in t["presentations"])] for k in range(2)],
    })


def evaluate(work, root, checkpoints, index):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits, pad

    assert torch.cuda.get_device_name() == DEVICE
    packet = work / "clock-routing-tokens.json"
    lock = work / "clock-routing-manifest.json"
    spec = read(lock)
    parsed = read(packet)
    assert spec["protocol"] == PROTOCOL
    assert spec["tokens_sha256"] == digest(packet)
    assert spec["source_sha256"] == digest(Path(__file__))
    assert spec["tokenizer_sha256"] == digest(root / "model" / "tokenizer.json")
    assert tuple(map(tuple,spec["layout"])) == DESIGN
    assert [row["id"] for row in parsed] == [row["id"] for row in spec["cases"]]
    seed, recipe, arm = RUNS[index]
    model, tok, stack, load = load_checkpoint(root,seed,recipe,arm)
    if arm != "pretrained":
        pins = read(checkpoints / "wikitext-manifest.json")["checkpoint_lock"]
        assert load["adapter_sha256"] == pins[f"{seed}-{arm}"]["checkpoint_sha256"]

    def read_logits(mode, labels):
        positions = [tok.encode(label, add_special_tokens=False) for label in labels]
        assert len({tuple(p) for p in positions}) == len(labels) and all(len(p) == 1 for p in positions)
        basis = model.lm_head.weight.detach().index_select(
            0, torch.tensor([p[0] for p in positions],device="cuda"),
        )
        plans = sorted(
            ((i,j,p[mode]) for i,row in enumerate(parsed) for j,p in enumerate(row["presentations"])),
            key=lambda field: (len(field[-1]),field[0],field[1]),
        )
        by_case = np.empty((len(parsed),len(DESIGN),len(labels)))
        timings = []
        for start in range(0,len(plans),BATCH):
            active = plans[start:start+BATCH]
            data,mask = pad([row[-1] for row in active],tok.pad_token_id)
            if start == 0:
                next_logits(model,stack,data,mask,projection=basis)
            torch.cuda.synchronize()
            start_time = perf_counter()
            out,_ = next_logits(model,stack,data,mask,projection=basis)
            values = out.tolist()
            timings.append({"seconds":perf_counter()-start_time,"width":data.size(1),"count":len(active)})
            for (i,j,_), scores in zip(active, values, strict=True):
                if DESIGN[j][-1]:
                    scores = scores[::-1] if mode == 0 else scores[:16][::-1]+scores[16:]
                by_case[i,j] = scores
        assert np.isfinite(by_case).all()
        return by_case.tolist(), timings

    route, route_timing = read_logits(0,ROUTE_LABELS)
    direct, direct_timing = read_logits(1,DIRECT_LABELS)
    write_json(work / f"clock-routing-reader-{index}.json", {
        "protocol":PROTOCOL,"index":index,"seed":seed,"arm":arm,"adapter_sha256":load["adapter_sha256"],
        "manifest_sha256":digest(lock),"source_sha256":digest(Path(__file__)),"gpu":DEVICE,
        "route_timing":route_timing,"direct_timing":direct_timing,
        "records":[{"id":row["id"],"route":r,"direct":d} for row,r,d in zip(parsed,route,direct,strict=True)],
    })


def strict_choices(scores):
    best = scores.max(axis=-1)
    return np.where((scores == best[...,None]).sum(axis=-1) == 1, scores.argmax(axis=-1), -1)


def summarize(work):
    lock = work / "clock-routing-manifest.json"
    spec = read(lock)
    cases = spec["cases"]
    n = len(cases)
    gold = np.asarray([row["targets"] for row in cases]).reshape(n,2,3)
    literal = np.asarray([row["literal"] for row in cases]).reshape(n,2,3)
    routes = np.asarray([row["route_to_edition"] for row in cases]).reshape(n,2,3,3)
    pinned = {lock.stem:digest(lock)}
    results = defaultdict(lambda: defaultdict(list))
    metrics = defaultdict(list)
    for index, (seed, _, arm) in enumerate(RUNS):
        path = work / f"clock-routing-reader-{index}.json"
        raw = read(path)
        assert (raw["protocol"],raw["index"],raw["seed"],raw["arm"],raw["gpu"]) == (PROTOCOL,index,seed,arm,DEVICE)
        assert raw["manifest_sha256"] == digest(lock) and raw["source_sha256"] == spec["source_sha256"]
        pinned[path.stem] = digest(path)
        assert [r["id"] for r in raw["records"]] == [r["id"] for r in cases]
        for mode in ("route","direct"):
            size = 3 if mode == "route" else 17
            scores = np.asarray([r[mode] for r in raw["records"]]).reshape(n,2,3,2,size)
            assert np.isfinite(scores).all()
            choices = strict_choices(scores.mean(axis=3))
            if mode == "route":
                results[arm]["clock"].append(choices == np.arange(3)[None,None,:])
                assert (routes[:,:,2,2] == 16).all()
                executed = np.take_along_axis(routes,choices.clip(min=0)[...,None],axis=-1)[...,0]
                choices = np.where(choices >= 0,executed,-1)
            results[arm][mode].append(choices == gold)
            timing = raw[mode+"_timing"]
            assert sum(entry["count"] for entry in timing) == n*len(DESIGN)
            metrics[arm].append({"mode":mode,"seed":seed,
                "gpu_ms_per_prompt":1000*sum(entry["seconds"] for entry in timing)/(n*len(DESIGN))})
    cells = {}
    draws = np.random.default_rng(381190).integers(n,size=(15000,n))

    def characterize(correct):
        return {surface:{"commit":float(correct[:,i,0].mean()),
                         "published":float(correct[:,i,1].mean()),
                         "ambiguity_abstention":float(correct[:,i,2].mean()),
                         "both_clocks":float(correct[:,i,:2].all(axis=-1).mean())}
                for i,surface in enumerate(SURFACES)}

    def boot(delta):
        return {"delta":float(delta.mean()),"paired_address_ci95":
                np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}

    differences = {}
    for arm, modes in results.items():
        # Keep each seed-address pair intact before averaging any correctness indicators.
        cells[arm] = {mode:characterize(np.stack(entries).reshape(-1,2,3)) for mode,entries in modes.items()}
        differences[arm] = {}
        for i, surface in enumerate(SURFACES):
            route_pair = np.stack(modes["route"])[:,:,i,:2].all(axis=-1).mean(axis=0)
            direct_pair = np.stack(modes["direct"])[:,:,i,:2].all(axis=-1).mean(axis=0)
            differences[arm][surface] = boot(route_pair-direct_pair)
    baseline = characterize(literal == gold)
    passed = all(differences[arm][s]["delta"]>=.20 and differences[arm][s]["paired_address_ci95"][0]>0
                 and cells[arm]["route"][s]["ambiguity_abstention"]>=.60
                 for arm in ("kam","dot","pretrained") for s in SURFACES)
    return {"protocol":PROTOCOL,"raw_sha256":pinned,"n":n,"estimate":cells,"literal":baseline,
            "oracle":{"both_clocks":1.0,"ambiguity_abstention":1.0},"routing_minus_direct":differences,
            "gpu_timing":dict(metrics),"decision":passed}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="phase",required=True)
    for phase, fields in (("freeze",("source","work","root")),
                          ("evaluate",("work","root","checkpoints")),("summary",("work","output"))):
        sub = stages.add_parser(phase)
        for field in fields:
            sub.add_argument(field,type=Path)
        if phase == "evaluate":
            sub.add_argument("--index",type=int,required=True,choices=range(len(RUNS)))
    args = cli.parse_args()
    if args.phase == "freeze":
        freeze(args.source,args.work,args.root)
    elif args.phase == "evaluate":
        evaluate(args.work,args.root,args.checkpoints,args.index)
    else:
        write_json(args.output,summarize(args.work))
