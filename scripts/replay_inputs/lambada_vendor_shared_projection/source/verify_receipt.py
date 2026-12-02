"""Verify the bounded E218 JSONL and report exactness plus matched CUDA-event timing."""
from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import json
from statistics import median

HERE = Path(__file__).resolve().parent
LAYOUTS = ("compact", "wide_prefix", "wide_shifted")
GATES = ("no_shared_algocheck_viable", "no_shared_pointer_launchable", "no_shared_bit_exact", "shared_exact")
CONFIG = {"id", "tile", "stages", "split_k", "reduction_scheme", "swizzle", "custom_option",
          "inner_shape", "cluster_shape", "numerical_impl_flags"}
WORK = 33554432
SEEDS = (2181909, 2181913, 2181917)
FNV = re.compile(r"[0-9a-f]{16}\Z")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def exactly_one(items, key):
    selected = items.get(key, [])
    check(len(selected) == 1, f"missing or repeated {key} receipt")
    return selected[0]


def grouped(data):
    groups = {}
    for row in data:
        kind = row["event"]
        groups.setdefault(kind, []).append(row)
    return groups


def checked_algo(rec):
    return (rec["status"] == 0 and rec.get("state") == 0
            and 0 <= rec.get("workspace_bytes", -1) <= WORK)


def score(rec):
    check(type(rec["attempted_launches"]) is int and 1 <= rec["attempted_launches"] <= 27,
          "wrong bounded launch count")
    checks = rec["checks_by_layout"]
    check([x["name"] for x in checks] == list(LAYOUTS)
          and all(type(v) is int and v >= 0 for x in checks for k,v in x.items() if k != "name"),
          "noncanonical per-layout fidelity counters")
    cross = [rec[name] for name in ("compact_prefix_bit_mismatches", "prefix_shifted_bit_mismatches",
                                   "compact_shifted_bit_mismatches")]
    check(all(type(v) is int and v >= 0 for v in cross), "invalid layout bit mismatch counts")
    integral = all(x[k] == 0 for x in checks for k in
                   ("exact_sentinel_misses", "fp64_sentinel_misses", "nonfinite_active", "nonzero_dead"))
    repeat = all(x["repeat_bit_mismatches"] == 0 for x in checks)
    if rec["launchable"]:
        check(rec["attempted_launches"] == 27 and len(rec["crop_fnv64_by_seed"]) == 3
              and all(len(a) == 3 and all(FNV.fullmatch(x) for x in a) for a in rec["crop_fnv64_by_seed"]),
              "complete fidelity run is missing published seeds or layouts")
    else:
        check(rec["refused_lane"] in LAYOUTS and rec["refused_seed"] in SEEDS and rec["launch_status"] != 0,
              "failed launch lacks exact disposition")
    exact = rec["launchable"] and integral and repeat and cross == [0, 0, 0]
    check(exact == rec["strict_exact"], "exactness flags conflict")
    if exact:
        check(all(len(set(a)) == 1 for a in rec["crop_fnv64_by_seed"]), "passing crop fingerprints disagree")
    return integral, exact


def verify(events):
    check(events and events[-1]["event"] == "terminal", "run terminated without a complete JSONL sink")
    items = grouped(events)
    t = exactly_one(items, "terminal")
    if t["status"] == "technical_stop":
        return {"study": "E218", "status": "technical_stop", "zero_shared_decision_available": False,
                "nonterminal_rows": len(events) - 1, "diagnostic": t["error"]}
    check(t["status"] in GATES, "invalid complete terminal status")
    h = exactly_one(items, "header")
    check(h["study"] == "E218" and h["n"] in (1024, 6144) and h["m"] == [160, 256] and h["k"] == 4096
          and h["seeds"] == list(SEEDS) and h["only_generated_data"] and "RTX PRO 6000" in h["device"]
          and h["cuda_runtime"] == h["cublaslt_cudart"] == 12080
          and h["workspace_bytes"] == WORK and h["heuristics_requested_per_m"] == 24
          and h["repetitions_per_seed_layout"] == 3,
          "unfrozen geometry, vendor runtime, CUDA device or budget")
    host = {int(s[1]): s[2:] for s in map(str.split, (HERE/"HOST_FIXTURE_FNV64.txt").read_text().splitlines())
            if int(s[0]) == h["n"]}
    keys = ("compact_input_fnv64", "wide_prefix_input_fnv64", "wide_shifted_input_fnv64", "weight_fnv64")
    check([x["seed"] for x in items["fixture"]] == list(SEEDS)
          and all([x[k] for k in keys] == host[x["seed"]] for x in items["fixture"]),
          "C++ CUDA branch synthetic payload differs from independent frozen host fixture")

    queries = items["heuristics"]
    check([(r["m"],r["requested"]) for r in queries] == [(160,24),(256,24),(160,1),(256,1)]
          and all(len(r["ranks"]) == r["returned"] <= r["requested"] and
                  [x["rank"] for x in r["ranks"]] == list(range(r["returned"])) for r in queries),
          "vendor queries did not preserve both bounded searches and independent rank-one defaults")
    candidates = items.get("candidate_check", [])
    allowed = {}
    for (name, result) in zip(("compact_rank_", "wide_rank_",
                             "compact_rank_one_default", "wide_rank_one_default"), queries):
        for r in result["ranks"]:
            if r["state"] == 0 and r["workspace_bytes"] <= WORK:
                allowed[name + str(r["rank"]) if name.endswith("_") else name] = r["descriptor_fingerprint_fnv64"]
    order = [name for r in range(24) for name in ("compact_rank_"+str(r), "wide_rank_"+str(r))]
    order += ["compact_rank_one_default", "wide_rank_one_default"]
    first_seen = []
    checks = {}
    names = []
    for i,r in enumerate(candidates):
        check(r["ordinal"] == i and set(r["config"]) == CONFIG
              and r["origin"] and FNV.fullmatch(r["descriptor_fingerprint_fnv64"])
              and all(allowed[n] == r["descriptor_fingerprint_fnv64"] for n in r["origin"]),
              "candidate does not preserve exact accepted vendor configuration membership")
        names.extend(r["origin"])
        positions = [order.index(v) for v in r["origin"]]
        check(positions == sorted(positions), "same opaque descriptor origins out of original search order")
        first_seen.append(positions[0])
        c,w = r["compact_check"], r["wide_check"]
        check(c["viable"] == checked_algo(c) and w["viable"] == checked_algo(w),
              "candidate descriptor check or workspace accounting changed")
        if c["viable"] and w["viable"]:
            checks[i] = r
    check(len(candidates) == t["candidate_union"] <= 50 and len(names) == len(set(names))
          and set(names) == set(allowed) and first_seen == sorted(first_seen), "bounded descriptor union coverage differs")
    all_trials = items.get("candidate_fidelity", [])
    check([x["ordinal"] for x in all_trials] == list(checks), "launch census misses checked dual configuration")
    launched = [r["ordinal"] for r in all_trials if r["result"]["launchable"]]
    passes = [r["ordinal"] for r in all_trials if score(r["result"])[1]]
    expected = GATES[3 if passes else 2 if launched else 1 if checks else 0]
    check(t["status"] == expected and t["both_shape_checks"] == len(checks)
          and t["launchable_on_all_three"] == len(launched) and t["strict_exact"] == len(passes)
          and t["selected_timed_ordinal"] == next(iter(passes), None), "terminal exactness decision does not reconcile")

    default = exactly_one(items, "default_check")
    default_check = all(default[s] is not None and checked_algo(default[s]) for s in ("compact","wide"))
    title = "default_fidelity"
    expected_time = False
    summary_default = None
    if default_check:
        r = exactly_one(items, title)
        integral,_ = score(r["result"])
        expected_time = r["result"]["launchable"] and integral
        check(r["timing_eligible"] == expected_time, "default timing eligibility missed structural integrity")
        summary_default = r["result"]
    else:
        check(title not in items, "default launched without both native vendor rank-one approvals")
    check(t["default_pair_timed"] == expected_time, "baseline timing terminal contradicts checks")

    defs = {"default_"+l for l in LAYOUTS}
    shares = {"shared_"+l for l in LAYOUTS}
    timings = {r["route"]:r for r in items.get("timing", [])}
    check(set(timings) == (defs if expected_time else set()) | (shares if passes else set())
          and len(timings) == t["timed_routes"] == len(items.get("timing", [])),
          "paired timing routes missing, repeated or promoted before exactness")
    for name,e in timings.items():
        check(e["m"] == (160 if name.endswith("_compact") else 256) and e["fixed_launches_per_sample"] == 24
              and len(e["microseconds_by_block"]) == 12
              and all(isfinite(x) and x > 0 for x in e["microseconds_by_block"]),
              "malformed synchronized event timing")
        pick = checks[passes[0]]["descriptor_fingerprint_fnv64"] if name.startswith("shared_") else allowed[
            "compact_rank_one_default" if name.endswith("_compact") else "wide_rank_one_default"]
        check(e["descriptor_fingerprint_fnv64"] == pick,"timing descriptor differs from frozen choice")

    def paired(before,after):
        if before not in timings or after not in timings:
            return None
        a = timings[before]["microseconds_by_block"]
        b = timings[after]["microseconds_by_block"]
        values = [x/y for x,y in zip(a,b)]
        return {"before_divided_by_after_each_block":values,"median_ratio":median(values),
                "after_faster_blocks":sum(v > 1 for v in values)}

    return {"study":"E218","status":t["status"],"synthetic_only":True,"kernel_identity_established":False,
            "role":"primary" if h["n"] == 1024 else "secondary",
            "frozen_runtime_and_geometry":h,"candidate_counts":{"union":len(candidates),"both_shape_checks":len(checks),
            "both_shape_pointer_launches":len(launched),"strict_exact":len(passes)},
            "exact_descriptor_ordinals":passes,"selected":checks[passes[0]] if passes else None,
            "default_own_rank_one_matrix_pair":summary_default,
            "median_microseconds_per_gemm_by_route":{name:median(r["microseconds_by_block"]) for name,r in timings.items()},
            "matched_ratios":{"shared_compact_vs_default_wide_shifted":paired("default_wide_shifted","shared_compact"),
                              "shared_compact_vs_default_compact":paired("default_compact","shared_compact"),
                              "shared_compact_vs_shared_wide_prefix":paired("shared_wide_prefix","shared_compact"),
                              "same_width_shared_shifted_vs_prefix":paired("shared_wide_prefix","shared_wide_shifted"),
                              "shape_defaults_compact_vs_native":paired("default_wide_shifted","default_compact")},
            "elapsed_s":t["elapsed_s"]}


def main(a):
    raw = a.receipt.read_bytes()
    events = [json.loads(s) for s in raw.splitlines()]
    report = {**verify(events), "jsonl_sha256":sha256(raw).hexdigest()}
    with a.output.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("E218 checked summary",report["status"])
    return 3 if report["status"] == "technical_stop" else 0


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    raise SystemExit(main(p.parse_args()))
