"""E162 matched guarded and full replays on exact native table shapes."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, perf_counter_ns

import numpy as np

from cache_geometry import ROOT, batches, ensure, read, save, sha
from e155_reader import Reader, compare, add
from guard import accepted, pooled


class Deadline(RuntimeError):
    pass


@dataclass
class Output:
    bits: np.ndarray
    pooled_margins: np.ndarray
    # Every accepted flag covers one original complete B4/B2 group.
    skipped: tuple = ()
    fallback_positions: tuple = ()
    probe_chunks: tuple = ()


def binary_pooled(bits):
    return np.asarray(pooled(bits.tolist()), dtype=np.float64)


def routed(reader, item, route, radius):
    if route in ("full", "shared"):
        bits = reader.table(item, route)
        return Output(bits, binary_pooled(bits))
    ensure(route == "guarded", "Unexpected route")
    prefix, originals = batches(item)
    base = reader.prefill(prefix)
    choices, probes, margins, skipped, fallback_positions = [], [], [], [], []
    start = 0
    for group in originals:
        proposal = reader.suffix(group, len(prefix), base, False)
        candidate = binary_pooled(proposal)
        accept = accepted(candidate.tolist(), radius)
        if accept:
            chosen, chosen_margins = proposal, candidate
        else:
            # Use the whole original, unreshaped group and both native views.
            chosen = reader.full(group)
            chosen_margins = binary_pooled(chosen)
            fallback_positions.extend(range(start, start + len(group)))
        start += len(group)
        choices.append(chosen)
        margins.append(chosen_margins)
        skipped.append(bool(accept))
        probes.append(proposal)
    return Output(np.concatenate(choices), np.concatenate(margins), tuple(skipped),
                  tuple(fallback_positions), tuple(probes))


def validated_geometry(cfg):
    ensure(sha(ROOT / "PROTOCOL.md") == cfg["protocol_sha256"] and
           sha(ROOT / "geometry-receipt.json") == cfg["geometry_receipt_sha256"] and
           sha(ROOT / "commissioning-decision.json") == cfg["commissioning_receipt_sha256"],
           "E162 source or commissioning commitment differs")
    admission = read(ROOT / "commissioning-decision.json")
    ensure(admission["experiment"] == "E162" and admission["cpu_admitted"] and
           admission["simulated_full_groups_avoided"] == 35 and admission["full_groups"] == 73 and
           admission["tables"] == 16 and admission["radius"] == .375 and
           admission["simulated_pooled_sign_or_tie_changes"] == 0 and
           admission["authenticates_before_opening"] and not admission["held_inputs_and_outputs_opened_by_calibrator"],
           "The original commissioning decision does not admit this run")
    geometry = read(ROOT / "geometry-receipt.json")
    ensure(geometry["held_wire_sha256"] == cfg["fresh_held_wire_sha256"] and
           geometry["protocol_sha256"] == cfg["protocol_sha256"] and geometry["previous_tables_reserved"] == 64
           and geometry["new_held_tables"] == cfg["held"]["tables"] == 48
           and geometry["new_held_exact_grid_aliases_to_previous"] == geometry["new_held_exact_grid_aliases_within"] == 0
           and geometry["previous_panel_exactly_reconstructed"] and geometry["no_labels_or_model_outputs_opened"],
           "Fresh table scope differs")
    ensure(all(geometry[k] == cfg["held"][k] for k in ("views", "b4", "b2")), "Batch layout counts differ")
    for name,key in (("e155_reader.py","e155_reader_sha256"),("cache_geometry.py","e155_geometry_helpers_sha256"),
                     ("e155-reader-plan.json","e155_config_sha256")):
        ensure(sha(ROOT/name)==cfg[key],"Inherited E155 code/shape changed")
    return admission, geometry


def open_fresh_source(cfg):
    path = ROOT / "private-new-held-inputs.json"
    ensure(sha(path)==cfg["fresh_held_wire_sha256"], "New held bytes changed")
    panel = read(path)
    counts = Counter()
    ensure(len(panel)==cfg["held"]["tables"],"Missing fixed fresh tables")
    for row in panel:
        ensure(set(row)=={"table_prefix","suffix_batches"} and len(row["table_prefix"])>=64 and
               len(row["suffix_batches"])>=2,"Source has noncanonical fields or table geometry")
        _,native=batches(row)
        ensure(all(len(b)==4 for b in native[:-1]) and len(native[-1]) in (2,4), "Source groupings changed")
        for group in native:
            counts[f"b{len(group)}"] += 1
            counts["views"] += len(group)
            ensure(all(0<len(r)<=4096 and all(type(t) is int and t>=0 for t in r) for r in group),
                   "Archived view outside E149 native carrier")
    ensure(dict(counts)=={k:cfg["held"][k] for k in ("views","b4","b2")}, "Exact view/width totals differ")
    return panel


def offline_comparison(results):
    full, probe, outcome = (results[k] for k in ("full","shared","guarded"))
    for row in results.values():
        ensure(np.array_equal(row.pooled_margins,binary_pooled(row.bits)), "Raw route and chosen pooled readout disagree")
    comparisons = {}
    for label,row in (("shared_vs_full",probe),("guarded_vs_full",outcome)):
        comparisons[label] = compare(row.bits,full.bits)
    missed = np.sign(outcome.pooled_margins)!=np.sign(full.pooled_margins)
    missed_shared = np.sign(probe.pooled_margins)!=np.sign(full.pooled_margins)
    # These audit bits never enter the latency comparison or output as rows.
    indices = list(outcome.fallback_positions)
    comparisons["guard_inline_probe_vs_shared"] = compare(np.concatenate(outcome.probe_chunks),probe.bits)
    if indices:
        comparisons["guard_fallback_vs_independent_full"] = compare(outcome.bits[indices],full.bits[indices])
    return comparisons, missed, missed_shared


def measure_panel(reader, panel, cfg, radius, deadline):
    clock = reader.torch.cuda
    spec = cfg["timing"]
    routes = cfg["routes"]
    rng = np.random.default_rng(spec["order_seed"])
    base = {i:[routes[x] for x in rng.permutation(len(routes))] for i in range(len(panel))}
    seen = Counter()
    log = {i:{r:[] for r in routes} for i in range(len(panel))}
    by_repeat = {i:[] for i in range(len(panel))}
    raw_metrics, warm_metrics = {}, {}
    for trial in range(spec["warmup_repeats"]+spec["measured_repeats"]):
        for index in map(int,rng.permutation(len(panel))):
            if monotonic()>=deadline:
                raise Deadline("Application holdout timer expired")
            item = panel[index]
            shift=(trial-1)%len(routes)
            sequence=base[index][shift:]+base[index][:shift]
            selected={}
            for position,mode in enumerate(sequence):
                clock.synchronize()
                baseline=clock.memory_allocated()
                clock.reset_peak_memory_stats()
                start=perf_counter_ns()
                selected[mode]=routed(reader,item,mode,radius)
                clock.synchronize()
                time_ns=perf_counter_ns()-start
                peak=clock.max_memory_allocated()-baseline
                ensure(time_ns>0 and peak>0,"Invalid synchronized time or incremental memory")
                if trial:
                    log[index][mode].append((time_ns,peak))
                    seen[mode,position]+=1
            compared, missed, missed_shared = offline_comparison(selected)
            storage = raw_metrics if trial else warm_metrics
            for key,row in compared.items():
                add(storage.setdefault(key,{}),row)
            if trial:
                selected_groups = selected["guarded"].skipped
                ensure(len(selected_groups)==len(item["suffix_batches"]),"Guard evaluated a revised group layout")
                by_repeat[index].append({"skipped":sum(selected_groups),"groups":len(selected_groups),
                                         "different":missed,"shared_different":missed_shared})
    ensure(len(seen)==len(routes)**2 and set(seen.values())=={len(panel)}, "Measured route positions not balanced")
    return log, by_repeat, raw_metrics, warm_metrics, {f"{r}:{i}":n for (r,i),n in seen.items()}


def intervals(draws):
    return [float(q) for q in np.quantile(draws,(.025,.975))]


def aggregate(log, repeats, cfg, observed, warm, balance):
    rng = np.random.default_rng(cfg["timing"]["bootstrap_seed"])
    n = len(log)
    boot = rng.integers(0,n,(cfg["timing"]["bootstrap_draws"],n))
    matrix = {r:np.array([np.median(np.asarray(t[r]),axis=0) for t in log.values()]) for r in cfg["routes"]}
    time_col = 0
    peak_col = 1
    comparison = {}
    for label,x,y in (("guarded_vs_full","guarded","full"),("guarded_vs_shared","guarded","shared"),
                     ("shared_vs_full","shared","full")):
        comparison[label] = {}
        for name,i in (("synced_time",time_col),("incremental_peak",peak_col)):
            ratios = matrix[x][:,i]/matrix[y][:,i]
            comparison[label][name] = {"paired_median_ratio":float(np.median(ratios)),
                "paired_median_reduction":float(1-np.median(ratios)),
                "conditional_reduction_95":intervals(1-np.median(ratios[boot],axis=1))}
    accepted_groups = np.array([sum(r["skipped"] for r in data) for data in repeats.values()])
    groups = np.array([sum(r["groups"] for r in data) for data in repeats.values()])
    claim_counts = np.array([len(data[0]["different"]) for data in repeats.values()])
    unique = {}
    for key in ("different","shared_different"):
        events=np.array([sum(int(row[key].sum()) for row in data) for data in repeats.values()])
        distinct=np.array([int(np.any(np.stack([row[key] for row in data]),axis=0).sum()) for data in repeats.values()])
        table_hits=distinct>0
        unique[key]={"measured_pooled_mismatches":int(events.sum()),"distinct_claims_with_mismatch":int(distinct.sum()),
                     "distinct_tables_with_mismatch":int(table_hits.sum()),"distinct_claims":int(claim_counts.sum()),
                     "measured_claim_decisions":int(claim_counts.sum()*cfg["timing"]["measured_repeats"]),
                     "conditional_distinct_claim_fraction_95":intervals(distinct[boot].sum(1)/claim_counts[boot].sum(1)),
                     "conditional_table_fraction_95":intervals(table_hits[boot].mean(1)),
                     "zero_event_table_upper_if_iid_95":float(1-.05**(1./n)) if not table_hits.any() else None}
    proportion = float(accepted_groups.sum()/groups.sum())
    gate = comparison["guarded_vs_full"]["synced_time"]
    t = cfg["timing"]
    checks = {"zero_pooled_decision_or_tie_mismatches":unique["different"]["measured_pooled_mismatches"]==0,
              "minimum_skip":proportion>=t["full_groups_skipped_min"],
              "minimum_median_gain":gate["paired_median_reduction"]>=t["minimum_time_gain"],
              "positive_gain_lower_bound":gate["conditional_reduction_95"][0]>0}
    ensure(observed["guarded_vs_full"]["pooled_sign_or_tie_changes"] == unique["different"]["measured_pooled_mismatches"],
           "Raw bit and direct pooled disagreement counts differ")
    return {"checks":checks,"engineering_gate_passed":all(checks.values()),"paired_tables":n,
            "time_and_peak":comparison,"absolute_medians": {
                r:{"per_table_ns":float(np.median(m[:,time_col])),
                   "per_table_incremental_peak_bytes":float(np.median(m[:,peak_col]))} for r,m in matrix.items()},
            "warm_unpooled_and_pooled_fidelity":warm,"measured_unpooled_and_pooled_fidelity":observed,
            "mismatch_counts":unique,"measured_group_decisions":int(groups.sum()),
            "measured_full_replays_skipped":int(accepted_groups.sum()),"full_group_skip_fraction":proportion,
            "conditional_skip_fraction_95":intervals(accepted_groups[boot].sum(1)/groups[boot].sum(1)),
            "measured_position_balance":balance,"paired_bootstrap_draws":cfg["timing"]["bootstrap_draws"],
            "conditional_scope":"fixed fresh exact-grid-distinct source tables and verified RTX runtime",
            "contains_no_raw_model_values_or_labels":True}


def fixture():
    # The edge-radius claim forces all four original rows to be replayed.
    item = {"table_prefix":[1,2], "suffix_batches":[[[3,1],[4,1],[3,2],[4,2]], [[5],[6]]]}
    saved = repr(item)

    def logits(pairs):
        v=np.asarray([(x,0) if i % 2 == 0 else (0,x) for x in pairs for i in range(2)],dtype=np.float32)
        return v.view(np.uint32)

    class Fake:
        def __init__(self):
            from types import SimpleNamespace
            self.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None,
                memory_allocated=lambda: 10, reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 20))
            self.calls=[]
        def prefill(self,p):
            ensure(p==[1,2],"Mock prefix changed")
            self.calls.append("prefill")
            return tuple(p)
        def suffix(self,group,p,base,audit):
            ensure(base==(1,2) and p==2 and not audit,"Mock cache mutated")
            self.calls.append(("suffix",tuple(map(tuple,group))))
            return logits([.375,2.] if len(group)==4 else [-1.])
        def full(self,group):
            self.calls.append(("full",tuple(map(tuple,group))))
            return logits([0.,1.] if len(group)==4 else [-1.25])
        def table(self,case,mode):
            p,groups=batches(case)
            if mode=="full":
                return np.concatenate([self.full(g) for g in groups])
            c=self.prefill(p)
            return np.concatenate([self.suffix(g,len(p),c,False) for g in groups])

    fd=Fake()
    guard=routed(fd,item,"guarded",.375)
    ensure(guard.skipped==(False,True) and guard.fallback_positions==(0,1,2,3) and
           guard.pooled_margins.tolist()==[0.,1.,-1.] and repr(item)==saved, "Round-trip fallback or tie fixture failed")
    _,native=batches(item)
    expected=["prefill",("suffix",tuple(map(tuple,native[0]))),("full",tuple(map(tuple,native[0]))),
              ("suffix",tuple(map(tuple,native[1])))]
    ensure(fd.calls==expected,"Whole original B4/B2 fixture call path differs")
    result={"guarded":guard,"shared":routed(Fake(),item,"shared",.375),"full":routed(Fake(),item,"full",.375)}
    metrics,different,shared=offline_comparison(result)
    ensure(different.tolist()==[False,False,False] and shared.tolist()==[True,False,False] and
           metrics["guard_fallback_vs_independent_full"]["raw_different"]==0 and
           metrics["guard_inline_probe_vs_shared"]["raw_different"]==0, "Shared/full diagnostics failed fixture")
    # Conditional view/dispatch aggregation uses identical table draws across arms.
    cfg={"routes":["shared","full","guarded"],"timing":{"bootstrap_seed":5,"bootstrap_draws":128,
         "measured_repeats":3,"warmup_repeats":1,"order_seed":8,
         "full_groups_skipped_min":.25,"minimum_time_gain":.10}}
    actual=measure_panel(Fake(),[item,item],cfg,.375,monotonic()+3.)
    ensure(all(len(v["guarded"])==3 for v in actual[0].values()) and
           set(actual[-1].values())=={2} and len(actual[-1])==9 and
           repr(item)==saved, "Three-pass position balance or source shape changed")
    d={0:{r:[(n,p)]*3 for r,n,p in (("full",100,20),("guarded",80,30),("shared",50,10))}}
    repeat={0:[{"skipped":1,"groups":2,"different":different,"shared_different":shared}]*3}
    measured={k:{a:(v if a.startswith("max_") else v*3) for a,v in row.items()} for k,row in metrics.items()}
    outcome=aggregate(d,repeat,cfg,measured,metrics,{})
    ensure(outcome["engineering_gate_passed"] and outcome["full_group_skip_fraction"]==.5 and
           outcome["mismatch_counts"]["shared_different"]["distinct_claims_with_mismatch"]==1,
           "Conditional holdout aggregation fixture failed")
    return {"whole_original_fallback_shape_verified":True,"exact_threshold_falls_back":True,
            "pooled_tie_unchanged":True,"one_prefix_per_table_in_guard":True,"source_bits_unchanged":True,
            "paired_timing_and_memory_summary_fixture":True,"gpu_invocations":0}


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--model-root",type=Path)
    arg.add_argument("--work",type=Path)
    arg.add_argument("--fixture",action="store_true")
    arg.add_argument("--verify-blind-geometry",action="store_true")
    ns=arg.parse_args()
    ensure(__debug__,"Pinned E155 and guard assertions must remain enabled")
    report=fixture()
    if ns.fixture:
        print("E162 fake CPU runner fixture passed.")
        return
    cfg=read(ROOT/"gpu-plan.json")
    admission, geometry=validated_geometry(cfg)
    if ns.verify_blind_geometry:
        panel=open_fresh_source(cfg)
        print("Verified the frozen E162 fresh label-free geometry with",len(panel),"tables.")
        return
    start=monotonic()
    terminal=ns.work/"terminal.json"
    ns.work.mkdir(mode=0o700)
    save(ns.work/"fixture.json",report)
    reader=Reader(ns.model_root,read(ROOT/"e155-reader-plan.json"))
    generated=reader.generated_check(read(ROOT/"e155-reader-plan.json"))
    ensure(generated["passed"],"Original E155 high-confidence cache geometry canary failed")
    save(ns.work/"hpg-generated-canary.json",generated)
    fresh=open_fresh_source(cfg)
    try:
        log,repeats,compare,warm,balance=measure_panel(reader,fresh,cfg,admission["radius"],
                                                     start+cfg["timing"]["application_deadline_s"])
    except Deadline:
        save(terminal,{"status":"application-deadline","fresh_held_scored_completely":False,"no_labels_opened":True})
        return
    result=aggregate(log,repeats,cfg,compare,warm,balance)
    ensure(result["measured_group_decisions"] == (geometry["b4"]+geometry["b2"])*3 and
           result["mismatch_counts"]["different"]["distinct_claims"] == geometry["views"]//2,
           "Matched measured cohort does not reconcile to the locked wire")
    result.update({"study":cfg["study"],"experiment":cfg["experiment"],"fixed_radius":admission["radius"],
                   "native_held_wire_sha256":cfg["fresh_held_wire_sha256"],"gpu_plan_sha256":sha(ROOT/"gpu-plan.json"),
                   "cpu_commissioning_sha256":cfg["commissioning_receipt_sha256"],"model":reader.info,
                   "application_elapsed_s":monotonic()-start,"no_labels_or_inference_accuracy":True,
                   "generated_canary_sha256":sha(ns.work/"hpg-generated-canary.json")})
    path=ns.work/"summary.json"
    save(path,result)
    save(terminal,{"status":"sealed-complete","aggregate_sha256":sha(path),"fresh_held_scored_completely":True,
                   "no_labels_opened":True})
    print("E162 guarded full, pooled fidelity and synchronized timings sealed.",flush=True)


if __name__=="__main__":
    main()
