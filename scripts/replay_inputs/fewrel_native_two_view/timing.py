"""Measure the selected mirrored reader policies on a new native panel."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

import policy

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "timing-protocol.json"
native = policy.native


def select(source, main_work, original, prior, out):
    spec = native.load(DESIGN)
    earlier = policy.exclusions(original, prior)
    for phase in ("calibration", "test"):
        earlier.update(p["pair"] for batch in policy.input_panel(main_work, phase).values() for p in batch)
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    results = {}
    for family in spec["families"]:
        labels, reader = policy.source_paths(source, family)
        pair_index = {}
        for row in native.rows(labels):
            pair,_source,key = [row[k] for k in ("pair_id","source_id","id")]
            if pair not in earlier:
                pair_index.setdefault(pair,{}).setdefault(_source,[]).append(key)
        subset = sorted(pair_index, key=lambda p:sha256(f"{spec['salt']}|{p}".encode()).digest())
        subset = subset[:spec["pairs_per_family"]]
        assert len(subset) == spec["pairs_per_family"]
        views = {r["id"]:r for r in native.rows(reader)}
        batch = []
        for pair in subset:
            groups = [[views[key] for key in ids] for _,ids in sorted(pair_index[pair].items())]
            assert len(groups) == 2
            for rows in groups:
                policy.conditions(rows)
            batch.append({"pair":pair,"groups":groups})
        results[family] = batch
    native.write(out / "blind.json",results)
    native.write(out / "input-seal.json",{
        "design_sha256":native.digest(DESIGN),"code_sha256":native.digest(Path(__file__)),
        "parent_code_sha256":native.digest(Path(policy.__file__)),
        "comparison_input_seal_sha256":native.digest(main_work / "input-seal.json"),
        "blind_sha256":native.digest(out / "blind.json"),"exclude_total":len(earlier),
        "family_counts":{f:len(v) for f,v in results.items()},"gold_in_reader_schema":False})


def evaluate_group(tool, rows, route, q):
    base = tool.mx.get_active_memory()
    tool.mx.reset_peak_memory()
    start = perf_counter()
    indices = policy.conditions(rows)

    def run(indices):
        views = [tool.view(rows[i],"role_phrase") for i in indices]
        values = tool.read([tokens for tokens,_ in views])
        assert values.shape == (len(views), 2) and np.isfinite(values).all()
        return mean((float(a)-float(b))*sign for (a,b),(_,sign) in zip(values,views,strict=True))

    if route == "reference":
        margin, count = run(indices["reference"]), 4
    else:
        initial = run(indices["initial"])
        if route == "fixed_two" or abs(initial) > q:
            margin, count = initial, 2
        else:
            margin, count = mean((initial,run(indices["complement"]))), 4
    elapsed = perf_counter() - start
    added_peak = max(tool.mx.get_peak_memory()-base,0)
    return (elapsed,added_peak,int(np.sign(margin)),count)


def run(model, main_work, out, result):
    spec = native.load(DESIGN)
    lock = native.load(out / "input-seal.json")
    assert lock["design_sha256"] == native.digest(DESIGN) and lock["code_sha256"] == native.digest(Path(__file__))
    assert lock["parent_code_sha256"] == native.digest(Path(policy.__file__))
    assert lock["blind_sha256"] == native.digest(out / "blind.json")
    assert lock["comparison_input_seal_sha256"] == native.digest(main_work / "input-seal.json")
    gate_path = main_work / "aggregate.json"
    compare = native.load(gate_path)
    for name,dig in compare["inputs"].items():
        assert native.digest(main_work / name) == dig
    eligible = ["reference"] + [m for m in ("fixed_two","adaptive") if compare["comparisons"][m]["passes"]]
    receipt = {"input_seal_sha256":native.digest(out / "input-seal.json"),
               "comparison_aggregate_sha256":native.digest(gate_path),"routes":eligible}
    if len(eligible) == 1:
        native.write(result,receipt | {"was_timed":False})
        return
    tool = policy.replicate.Larger(model)
    assert tool.runtime == native.load(main_work / "score-seal-test.json")["verified_runtime"]
    sample = native.load(out / "blind.json")
    outcomes = []
    warmups = 2
    for h,family in enumerate(spec["families"]):
        q = compare["thresholds"][family]["q"]
        for j,pair in enumerate(sample[family]):
            for k,rows in enumerate(pair["groups"]):
                for block in range(3 if j>=warmups else 1):
                    shift = (h+j+k+block)%len(eligible)
                    order = eligible[shift:]+eligible[:shift]
                    cell = {arm:evaluate_group(tool,rows,arm,q) for arm in order}
                    if j>=warmups:
                        outcomes.append(cell)
            print("timed",family,j+1,len(sample[family]),flush=True)
    stats, ref = {}, [row["reference"] for row in outcomes]
    assert len(ref) == 180
    p95_ref = float(np.quantile([x[0] for x in ref],.95))
    for route in eligible:
        rows = [r[route] for r in outcomes]
        p95 = float(np.quantile([x[0] for x in rows],.95))
        med_ratio = median(a[0]/b[0] for a,b in zip(rows,ref,strict=True))
        agree = sum(a[2] == b[2] for a,b in zip(rows,ref,strict=True))
        first_pass = sum(a[3] == 2 for a in rows)
        stats[route]={"median_ms":1000*median(x[0] for x in rows),"p95_ms":1000*p95,
                      "median_incremental_mib":median(x[1] for x in rows)/1024**2,
                      "paired_median_elapsed_ratio":med_ratio,"p95_elapsed_ratio":p95/p95_ref,
                      "decisions_matching_reference":agree,"views_skipped":2*first_pass,
                      "view_savings":first_pass/(2*len(rows)),
                      "practical_gate_passes":(med_ratio <= spec["advance"]["max_paired_median_elapsed_ratio"]
                          and p95/p95_ref <= spec["advance"]["max_elapsed_p95_ratio"]
                          and agree/len(rows) >= spec["advance"]["minimum_source_decision_parity_with_reference"])}
    native.write(result,receipt | {"was_timed":True,"timed_source_repeats":len(ref),"runtime":tool.runtime,
                                    "per_route":stats,"trace_sha256":sha256(str(outcomes).encode()).hexdigest()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("select","time"))
    for name in ("source","main","original","out","model","result"):
        ap.add_argument(f"--{name}",type=Path,required=name in ("main","out"))
    ap.add_argument("--prior",nargs="+",type=Path)
    args=ap.parse_args()
    if args.phase=="select":
        select(args.source,args.main,args.original,args.prior,args.out)
    else:
        run(args.model,args.main,args.out,args.result)
