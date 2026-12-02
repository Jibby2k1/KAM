"""Synthetic positive, negative, and technical-stop receipt checks for E218."""
from copy import deepcopy
from pathlib import Path

from verify_receipt import CONFIG, LAYOUTS, SEEDS, WORK, check, verify


def setup(case):
    host = {int(s[1]): s[2:] for s in map(str.split, Path("HOST_FIXTURE_FNV64.txt").read_text().splitlines())
            if int(s[0]) == 1024}
    seed_fields = ("compact_input_fnv64","wide_prefix_input_fnv64","wide_shifted_input_fnv64","weight_fnv64")
    events = [{"event":"header","study":"E218","n":1024,"m":[160,256],"k":4096,"seeds":list(SEEDS),
                "only_generated_data":True,"device":"NVIDIA RTX PRO 6000","cuda_runtime":12080,"cublaslt_cudart":12080,
                "workspace_bytes":WORK,"heuristics_requested_per_m":24,"repetitions_per_seed_layout":3}]
    for seed in SEEDS:
        events.append({"event":"fixture","seed":seed, **dict(zip(seed_fields,host[seed]))})
    contains = case != "zero"
    numeral = "a"*16
    for m,k in ((160,24),(256,24),(160,1),(256,1)):
        events.append({"event":"heuristics","m":m,"requested":k,"returned":int(contains),
                       "ranks":[{"rank":0,"state":0,"workspace_bytes":123,"descriptor_fingerprint_fnv64":numeral}] if contains else []})
    yes = {"status":0,"state":0,"workspace_bytes":123,"viable":True}
    no = {"status":8,"viable":False}
    if contains:
        events.append({"event":"candidate_check","ordinal":0,"descriptor_fingerprint_fnv64":numeral,
                     "origin":["compact_rank_0","wide_rank_0","compact_rank_one_default","wide_rank_one_default"],
                     "config":dict.fromkeys(CONFIG,{}),"compact_check":yes,"wide_check":yes if case!="one" else no})
    exact = case=="exact"
    launchable = case in ("exact","nonexact")
    base = {"attempted_launches":27 if launchable else 1,"launchable":launchable,"strict_exact":exact,
            "compact_prefix_bit_mismatches":int(case=="nonexact"),"prefix_shifted_bit_mismatches":0,
            "compact_shifted_bit_mismatches":int(case=="nonexact"),
            "checks_by_layout":[{"name":l,"repeat_bit_mismatches":0,"exact_sentinel_misses":0,"fp64_sentinel_misses":0,
                                 "nonfinite_active":0,"nonzero_dead":0} for l in LAYOUTS],
            "crop_fnv64_by_seed":[[numeral]*3 for _ in SEEDS] if launchable else []}
    if not launchable:
        base.update(refused_lane="compact",refused_seed=SEEDS[0],launch_status=7)
    dual = case not in ("zero","one")
    if dual:
        events.append({"event":"candidate_fidelity","ordinal":0,"result":base})
    events.append({"event":"default_check","compact":yes if launchable else None,"wide":yes if launchable else None})
    if launchable:
        events.append({"event":"default_fidelity","timing_eligible":True,"result":base})
    for prefix in (("default","shared") if exact else ("default",) if launchable else ()):
        for i,name in enumerate(LAYOUTS):
            v = [float(10+i*(3 if prefix=="default" else 2))]*12
            events.append({"event":"timing","route":prefix+"_"+name,"m":160 if i==0 else 256,
                           "fixed_launches_per_sample":24,"microseconds_by_block":v,"descriptor_fingerprint_fnv64":numeral})
    out = ("shared_exact" if exact else "no_shared_bit_exact" if launchable else
           "no_shared_pointer_launchable" if dual else "no_shared_algocheck_viable")
    events.append({"event":"terminal","status":out,"candidate_union":int(contains),"both_shape_checks":int(dual),
                   "launchable_on_all_three":int(launchable),"strict_exact":int(exact),
                   "selected_timed_ordinal":0 if exact else None,"default_pair_timed":launchable,
                   "timed_routes":6 if exact else 3 if launchable else 0,"elapsed_s":12.})
    return events


def main():
    for case in ("zero","one","refused","nonexact","exact"):
        e = setup(case)
        v = verify(e)
        check(v["status"] == e[-1]["status"], "synthetic bounded decision not reproduced")
        if case=="exact":
            x=v["matched_ratios"]["shared_compact_vs_default_wide_shifted"]
            check(x["median_ratio"]==1.6 and x["after_faster_blocks"]==12,"matched timing omitted routes")
    real = setup("exact")
    mut = deepcopy(real)
    mut[-1]["selected_timed_ordinal"] = 1
    try:
        verify(mut)
    except ValueError:
        pass
    else:
        raise AssertionError("scope mismatch would masquerade as exact selection")
    stop = verify([{"event":"terminal","status":"technical_stop","error":"fixture"}])
    check(stop["status"]=="technical_stop" and not stop["zero_shared_decision_available"],"technical error reported as absence")
    print("E218 generated receipt checks: zero, one-shape, launch-refused, parity miss, exact, timing, technical stop, and tamper passed.")


if __name__ == "__main__":
    main()
