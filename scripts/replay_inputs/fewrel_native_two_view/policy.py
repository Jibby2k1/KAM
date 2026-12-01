"""Test a fixed two-view and calibrated four-view completion policy."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

import replicate

HERE = Path(__file__).resolve().parent
SPEC = HERE / "protocol.json"
native = replicate.native
ALLOWED = {"id", "asked_role", "relation_label", "relation_gloss", "tokens", "candidate_spans"}
ARMS = ("reference", "initial", "complement")


def protocol():
    return native.load(SPEC)


def source_paths(source, family):
    _, manifest = native.input_lock(source)
    paths = [source / "primary" / f"{view}-{family}.jsonl" for view in ("labels", "reader-literal")]
    for p in paths:
        pin = manifest["artifact_commitments"][p.relative_to(source).as_posix()]
        assert native.digest(p) == pin["sha256"]
    return paths


def exclusions(original, prior):
    original_lock = native.load(original / "input-lock.json")
    old_file = original / "blind-case-pairs.json"
    assert native.digest(old_file) == original_lock["sha256"]
    initial = {pair["pair"] for rows in native.load(old_file).values() for pair in rows}
    recent = set()
    for work in prior:
        file = work / "blind-natural.json"
        assert native.digest(file) == native.load(work / "input-seal.json")["case_sha256"]
        recent.update(e["pair_id"] for rows in native.load(file).values() for e in rows)
    return initial | recent


def conditions(rows):
    assert len(rows) == 4
    assert all(set(row) == ALLOWED for row in rows)
    key = [(row["asked_role"], row["candidate_spans"][0][0] < row["candidate_spans"][1][0]) for row in rows]
    assert set(key) == {(r, layout) for r in ("subject", "object") for layout in (False, True)}
    return {
        "reference": [0, 1, 2, 3],
        "initial": [i for i, (_, earlier_first) in enumerate(key) if not earlier_first],
        "complement": [i for i, (_, earlier_first) in enumerate(key) if earlier_first],
    }


def select(source, original, prior, work):
    spec = protocol()
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    excluded = exclusions(original, prior)
    panels = {"calibration": {}, "test": {}}
    for family in spec["families"]:
        label_file, reader_file = source_paths(source, family)
        pair_index = {}
        for row in native.rows(label_file):
            p, source_id, row_id = (row[field] for field in ("pair_id", "source_id", "id"))
            if p not in excluded:
                pair_index.setdefault(p, {}).setdefault(source_id, []).append(row_id)
        ncal, ntest = (spec[f"{stage}_pairs_per_family"] for stage in panels)
        ranked = sorted(pair_index, key=lambda p: sha256(f"{spec['salt']}|{p}".encode()).digest())[:ncal + ntest]
        assert len(ranked) == ncal + ntest
        candidates = {r["id"]: r for r in native.rows(reader_file)}
        eligible = []
        for pair in ranked:
            groups = [[candidates[row_id] for row_id in ids] for _, ids in sorted(pair_index[pair].items())]
            assert len(groups) == 2 and len({r["id"] for g in groups for r in g}) == 8
            for rows in groups:
                conditions(rows)
            eligible.append({"pair": pair, "groups": groups})
        panels["calibration"][family] = eligible[:ncal]
        panels["test"][family] = eligible[ncal:]
    private_paths = {stage: work / f"blind-{stage}.json" for stage in panels}
    for stage, panel in panels.items():
        native.write(private_paths[stage], panel)
    native.write(work / "input-seal.json", {
        "protocol_sha256":native.digest(SPEC), "code_sha256":native.digest(Path(__file__)),
        "source_manifest_sha256":native.digest(source / "split-manifest.json"),
        "model_protocol_sha256":native.digest(replicate.PROTOCOL), "model_lock_sha256":native.digest(replicate.MODEL_LOCK),
        "model_reader_sha256":native.digest(Path(replicate.__file__)), "prompt_renderer_sha256":native.digest(replicate.REPAIR),
        "original_exclusion_seal_sha256":native.digest(original / "input-lock.json"),
        "explicit_prompt_exclusion_seals_sha256":[native.digest(p / "input-seal.json") for p in prior],
        "distinct_excluded_pairs":len(excluded),
        "stages":{stage:{"sha256":native.digest(path),
                        "pairs":{f:len(v) for f,v in panels[stage].items()}} for stage,path in private_paths.items()},
        "gold_fields_in_inference_rows":False,
    })


def input_panel(work, stage):
    lock = native.load(work / "input-seal.json")
    assert lock["protocol_sha256"] == native.digest(SPEC) and lock["code_sha256"] == native.digest(Path(__file__))
    assert lock["model_reader_sha256"] == native.digest(Path(replicate.__file__))
    assert lock["prompt_renderer_sha256"] == native.digest(replicate.REPAIR)
    for key, file in (("model_protocol_sha256", replicate.PROTOCOL), ("model_lock_sha256", replicate.MODEL_LOCK)):
        assert lock[key] == native.digest(file)
    blind = work / f"blind-{stage}.json"
    assert native.digest(blind) == lock["stages"][stage]["sha256"]
    return native.load(blind)


def score_group(tool, rows, rotation):
    indices = conditions(rows)
    encoded = [tool.view(r, "role_phrase") for r in rows]
    assert sorted(s for _,s in encoded) == [-1,-1,1,1]
    result = {}
    for arm in ARMS[rotation:] + ARMS[:rotation]:
        idx = indices[arm]
        started = perf_counter()
        logits = tool.read([encoded[i][0] for i in idx])
        elapsed = perf_counter() - started
        assert logits.shape == (len(idx), 2) and np.isfinite(logits).all()
        result[arm] = {"positions":idx,"answer_logits":logits.tolist(),"forward_seconds":elapsed}
    return {"arms":result,"ids":[r["id"] for r in rows],
            "alignment":[s for _,s in encoded],"token_lengths":[len(ids) for ids,_ in encoded]}


def paths_for(work, stage):
    return (work / f"private-{stage}", work / f"score-seal-{stage}.json")


def score(work, stage, model):
    data = input_panel(work, stage)
    cal = work / "calibration-seal.json"
    if stage == "test":
        assert cal.is_file() and native.load(cal)["input_seal_sha256"] == native.digest(work / "input-seal.json")
    partial, seal = paths_for(work, stage)
    assert not seal.exists()
    partial.mkdir(mode=0o700, exist_ok=True)
    tool = replicate.Larger(model)
    realized = {"input_seal_sha256":native.digest(work / "input-seal.json"),
                "verified_runtime":tool.runtime,
                "calibration_sha256":native.digest(cal) if stage=="test" else None}
    if stage == "test":
        frozen = native.load(work / "score-seal-calibration.json")
        assert native.load(cal)["calibration_scores_sha256"] == native.digest(work / "score-seal-calibration.json")
        assert frozen["verified_runtime"] == tool.runtime
    runtime_path = partial / "runtime.json"
    if not runtime_path.exists():
        native.write(runtime_path, realized)
    assert native.load(runtime_path) == realized
    summary = {}
    for family_index, family in enumerate(protocol()["families"]):
        files = []
        for i,pair in enumerate(data[family]):
            out = partial / f"{family}-{i:04d}.json"
            if out.exists():
                assert native.load(out)["pair"] == pair["pair"]
            else:
                temp = out.with_suffix(".partial")
                temp.unlink(missing_ok=True)
                groups = [score_group(tool, rows, (family_index+i+j)%3) for j,rows in enumerate(pair["groups"])]
                native.write(temp, {"pair":pair["pair"],"groups":groups})
                temp.replace(out)
            files.append(native.digest(out))
            if (i+1)%16 == 0:
                print(stage,family,i+1,len(data[family]),flush=True)
        summary[family] = files
    native.write(seal, realized | {"stage":stage, "private_row_digests_by_family":summary})


def frozen_scores(work, stage):
    panel = input_panel(work, stage)
    data, path = paths_for(work, stage)
    seal = native.load(path)
    assert seal["input_seal_sha256"] == native.digest(work / "input-seal.json")
    if stage == "test":
        assert seal["calibration_sha256"] == native.digest(work / "calibration-seal.json")
    results = {}
    for family, digs in seal["private_row_digests_by_family"].items():
        assert len(digs) == len(panel[family])
        data_rows = []
        for index, (dig, example) in enumerate(zip(digs,panel[family],strict=True)):
            f = data / f"{family}-{index:04d}.json"
            assert native.digest(f) == dig
            row = native.load(f)
            assert row["pair"] == example["pair"]
            for scores, inputs in zip(row["groups"],example["groups"],strict=True):
                assert scores["ids"] == [r["id"] for r in inputs]
                assert {arm:score["positions"] for arm,score in scores["arms"].items()} == conditions(inputs)
            data_rows.append(row)
        results[family] = data_rows
    return results


def margins(group):
    alignment = group["alignment"]
    result = {}
    for arm, item in group["arms"].items():
        result[arm] = mean((a - b)*alignment[i] for i,(a,b) in zip(item["positions"], item["answer_logits"], strict=True))
    result["staged"] = mean((result["initial"], result["complement"]))
    return result


def calibrate(work):
    data = frozen_scores(work, "calibration")
    thresholds = {}
    for family, pairs in data.items():
        rows = [[margins(group) for group in pair["groups"]] for pair in pairs]
        errors = [max(abs(m["reference"] - m["initial"]) for m in two) for two in rows]
        thresholds[family] = {"q":max(errors),"calibration_pairs":len(pairs),
                              "positive_extrapolation_upper_probability_if_exchangeable":1/(1+len(pairs))}
    native.write(work / "calibration-seal.json", {
        "input_seal_sha256":native.digest(work / "input-seal.json"),
        "calibration_scores_sha256":native.digest(work / "score-seal-calibration.json"),
        "gold_opened":False,"thresholds":thresholds,
    })
    print({f:t["q"] for f,t in thresholds.items()},flush=True)


def truth(group, labels):
    records = [labels[key] for key in group["ids"]]
    target, = {1 if r["head_first"] else -1 for r in records}
    assert all(target*s == 1-2*r["gold_slot"] for r,s in zip(records,group["alignment"],strict=True))
    return target


def summary(work, source, output):
    spec = protocol()
    data = frozen_scores(work,"test")
    assert native.load(work / "input-seal.json")["source_manifest_sha256"] == native.digest(source / "split-manifest.json")
    thresholds = native.load(work / "calibration-seal.json")["thresholds"]
    ref, policies = {}, {"fixed_two":{}, "adaptive":{}, "staged_full":{}}
    clocks = {arm:[] for arm in ARMS}
    family_metrics = {}
    for family in spec["families"]:
        label_file, _ = source_paths(source,family)
        labels = {row["id"]:row for row in native.rows(label_file)}
        q = thresholds[family]["q"]
        counts = Counter()
        ref[family] = []
        for method in policies:
            policies[method][family] = []
        for pair in data[family]:
            flags = {k:[] for k in (*policies,"reference")}
            violation = False
            for group in pair["groups"]:
                target = truth(group,labels)
                m = margins(group)
                accept = abs(m["initial"]) > q
                violation |= abs(m["reference"] - m["initial"]) > q
                scores = {"reference":m["reference"],"fixed_two":m["initial"],"staged_full":m["staged"],
                          "adaptive":m["initial"] if accept else m["staged"]}
                for k,v in scores.items():
                    flags[k].append(v*target>0)
                    counts[k+"_source_disagreement"] += bool(np.sign(v) != np.sign(m["reference"]))
                counts["accepted_sources"] += accept
                counts["accepted_source_disagreement"] += bool(accept and np.sign(scores["adaptive"]) != np.sign(m["reference"]))
                counts["maximum_initial_drift"] = max(counts["maximum_initial_drift"],abs(m["reference"] - m["initial"]))
                counts["maximum_staged_drift"] = max(counts["maximum_staged_drift"],abs(m["reference"] - m["staged"]))
                full = group["arms"]["reference"]["answer_logits"]
                matched = 0
                for arm in ("initial","complement"):
                    for j,i in enumerate(group["arms"][arm]["positions"]):
                        # The captured FP32 casts represent the exact model output values.
                        a = np.asarray(group["arms"][arm]["answer_logits"][j],dtype=np.float32).view(np.uint32)
                        b = np.asarray(full[i],dtype=np.float32).view(np.uint32)
                        matched += int((a == b).sum())
                counts["exact_answer_logit_bits"] += matched
                for arm in ARMS:
                    clocks[arm].append(group["arms"][arm]["forward_seconds"])
            counts["pair_discrepancy_exceeds_q"] += violation
            ref[family].append(all(flags["reference"]))
            for method in policies:
                policies[method][family].append(all(flags[method]))
        n = len(data[family])
        family_metrics[family] = dict(counts) | {"pairs":n,"source_count":2*n,
            "exact_answer_logit_bit_denominator":16*n,
            "pair_em_correct":{"reference":sum(ref[family]), **{k:sum(a[family]) for k,a in policies.items()}}}
    f = spec["families"]
    n = spec["test_pairs_per_family"]
    indices = np.random.default_rng(449701).integers(0,n,size=(8192,len(f),n))
    baselines = np.asarray([ref[family] for family in f],dtype=np.int8)
    totals = Counter()
    for stats in family_metrics.values():
        for k, v in stats.items():
            if k.endswith("source_disagreement") or k in ("source_count", "accepted_sources"):
                totals[k] += v
    comparisons = {}
    for method, table in policies.items():
        a = np.asarray([table[family] for family in f],dtype=np.int8)
        diff = a-baselines
        boot = np.take_along_axis(diff[None,:,:], indices, axis=-1).mean((1,2))
        interval = np.quantile(boot,(0.025,0.975)).tolist()
        comparisons[method] = {"correct_pairs":int(a.sum()),"pair_em":float(a.mean()),
            "gap_vs_full":float(diff.mean()),"paired_interval":interval,
            "reference_source_decision_parity":1-totals[method+"_source_disagreement"]/totals["source_count"]}
    adaptive = comparisons["adaptive"]
    adaptive["view_savings"] = totals["accepted_sources"]/(2*totals["source_count"])
    gate = spec["adaptive_gate"]
    adaptive["passes"] = (adaptive["paired_interval"][0] >= gate["paired_lower_bound_min"]
        and adaptive["reference_source_decision_parity"] >= gate["reference_source_decision_parity_min"]
        and adaptive["view_savings"] >= gate["view_savings_min"])
    comparisons["fixed_two"]["passes"] = (
        comparisons["fixed_two"]["paired_interval"][0] >= spec["fixed_two_gate"]["paired_lower_bound_min"])
    report = {"inputs":{name:native.digest(work / name) for name in
              ("input-seal.json","score-seal-calibration.json","calibration-seal.json","score-seal-test.json")},
              "thresholds":thresholds,"test":family_metrics,
              "reference":{"correct_pairs":int(baselines.sum()),"pairs":int(baselines.size),"pair_em":float(baselines.mean())},
              "comparisons":comparisons,"diagnostic_forward_median_milliseconds":{k:1000*median(v) for k,v in clocks.items()},
              "adaptive_end_to_end_timed":False}
    native.write(output,report)
    print(json.dumps({"reference":report["reference"],"comparisons":comparisons},indent=2),flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("select","score-calibration","calibrate","score-test","summary"))
    for name in ("work","source","original","model","output"):
        ap.add_argument(f"--{name}",type=Path,required=name=="work")
    ap.add_argument("--prior",type=Path,nargs="+")
    args=ap.parse_args()
    if args.phase=="select":
        select(args.source,args.original,args.prior,args.work)
    elif args.phase.startswith("score"):
        score(args.work,args.phase.split("-",1)[1],args.model)
    elif args.phase=="calibrate":
        calibrate(args.work)
    else:
        summary(args.work,args.source,args.output)
