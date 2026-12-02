"""Authenticate E200 and E214 scalar seals before reading the frozen source role map."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from struct import pack

import numpy as np

from common import HERE, checked, digest, key, read, require, write
from crossover import MODES
from decomposition import CENTERS
from grade import sort_roles
from layerwise import ENERGY, STATS, topology
from run_layerwise import locked


NAMED_CENTERS = ("true_center", "sham_center")
INV = {"a": "b", "b": "a"}
ROW_KEYS = {"id", "context_tokens", "target_tokens", "word_nll", "greedy_word", "greedy_tokens"}
OUT_STATS = ("interaction_rms", "interaction_linf", "content_effect_rms_at_sham_slot", "content_effect_rms_at_real_slot",
             "slot_effect_rms_at_sham_content", "slot_effect_rms_at_real_content", "anchor_rms", "relative_interaction_rms")


def scores(rows, source):
    require(tuple(sorted(rows)) == tuple(sorted(MODES)), "Original score mode denominator changed")
    shape = None
    for mode in MODES:
        require(len(rows[mode]) == source["rows"], "Original score row count changed")
        current = []
        for i, r in enumerate(rows[mode]):
            require(set(r) == ROW_KEYS and type(r["id"]) is int and r["id"] == i
                    and type(r["target_tokens"]) is int and r["target_tokens"] > 0
                    and type(r["context_tokens"]) is int and r["context_tokens"] > 32
                    and type(r["word_nll"]) is float and isfinite(r["word_nll"]) and r["word_nll"] >= 0
                    and type(r["greedy_tokens"]) is type(r["greedy_word"]) is int and
                    0 <= r["greedy_tokens"] <= r["target_tokens"] and r["greedy_word"] == int(r["greedy_tokens"]==r["target_tokens"]),
                    "Original scalar type, alignment or target/greedy integrity failed")
            current.append((r["context_tokens"], r["target_tokens"]))
        if shape is None:
            shape = current
        require(shape == current, "Original cross-view target dimensions differ")
    require(sum(t for _,t in shape) == source["target_tokens"] and
            Counter(str(t) for _,t in shape) == Counter(source["target_token_histogram"]), "Source target counts differ")
    return shape


def check_trace(values, shape, lock):
    stages, _, edges = topology(lock["layers"])
    index = {name:i for i,name in enumerate(stages)}
    before = [index[a] for a,_,_ in edges]
    after = [index[b] for _,b,_ in edges]
    off = [i for i,e in enumerate(edges) if e[2] is None]
    tol = lock["scaled_energy_closure_tolerance"]
    require(len(values) == len(shape), "Blinded word trace denominator changed")
    for i, (row, (ctx,t)) in enumerate(zip(values, shape, strict=True)):
        require(set(row) == {"id","context_tokens","target_tokens","centers"}
                and (row["id"],row["context_tokens"],row["target_tokens"]) == (i,ctx,t)
                and set(row["centers"]) == set(CENTERS), "Blinded word indices or center keys differ")
        for center in row["centers"].values():
            require(set(center) == {"stages","edges"} and all(
                type(v) in (float,int) and isfinite(v) for a in center.values() for r in a for v in r),
                "Trace file contains fields outside the scalar allowlist")
            s,e = np.asarray(center["stages"]),np.asarray(center["edges"])
            require(s.shape == (len(stages),len(STATS)) and e.shape == (len(edges),len(ENERGY))
                    and (s>=0).all() and (e[:,[0,3]]>=0).all() and (e[off,3]==0).all()
                    and (s[0,:6]==0).all(), "Blinded trace dimensions, sign, or embedding invariants differ")
            previous,new = s[before,0],s[after,0]
            scale = np.maximum(1,np.maximum.reduce([previous,new,e[:,0],np.abs(e[:,1])]))
            require((np.abs(e[:,2]-e[:,0]-e[:,1]) <= tol*scale).all()
                    and (np.abs(e[:,2]-new+previous) <= tol*scale).all()
                    and (s[:,0] <= s[:,1]**2 + tol*np.maximum(1,s[:,0])).all(),
                    "Independent trace RMS/Linf or energy accounting check failed")


def parent_records(path, cfg, parent, lock, source, models):
    pin = lock["e200_score_seal_sha256"]
    terminal = read(path/"terminal.json")
    seal = checked(path/"score-seal.json",pin)
    require(terminal["status"] == "sealed-complete" and terminal["held_wire_opened"] is True
            and terminal["score_seal_sha256"] == pin and 0 < terminal["elapsed_seconds"] <= parent["limits"]["physical_s"]
            and seal["study"] == parent["study"] and seal["runtime"] == cfg["runtime"] and seal["modes"] == list(MODES)
            and seal["same_e190_wire_sha256"] == source["held_wire_sha256"]
            and seal["source_receipt_sha256"] == cfg["source_receipt_sha256"]
            and seal["protocol_sha256"] == digest(HERE/"DECOMPOSITION_PROTOCOL.md")
            and seal["lock_sha256"] == digest(HERE/"DECOMPOSITION_LOCK.json")
            and seal["fixture_sha256"] == digest(HERE/"generated-decomposition-fixture.json")
            and seal["held_wire_opened_after_admission"] is True and seal["scorer_roles_available"] is False
            and seal["vocabulary_vectors_persisted"] is False
            and set(seal["scalar_record_sha256"]) == set(models), "Exact E200 scalar seal is missing or changed")
    admission = checked(path/"timing-admission.json",seal["admission_sha256"])
    require(admission["go"] is True and admission["held_wire_opened"] is False and admission["roles_available"] is False
            and set(admission["checkpoints"]) == set(models), "Historical E200 pre-wire admission invalid")
    rows = {}
    for assignment in lock["checkpoints"]:
        tag = key(assignment)
        item = checked(path/f"private-{tag}.json",seal["scalar_record_sha256"][tag])
        require(item["checkpoint"] == tag and item["adapter_sha256"] == models[tag]["adapter_sha256"] and
                item["held_wire_sha256"] == source["held_wire_sha256"], "Historical selected model or source changed")
        scores(item["by_mode"], source)
        rows[tag] = item["by_mode"]
    return rows


def current_records(path, pin, cfg, lock, source, models):
    t = read(path/"terminal.json")
    s = checked(path/"score-seal.json",pin)
    stages,rstream,edges = topology(lock["layers"])
    limit = lock["limits"]
    tags = {key(x) for x in lock["checkpoints"]}
    require(t["status"] == "sealed-complete" and t["held_wire_opened"] is True
            and t["score_seal_sha256"] == pin and 0 < t["elapsed_seconds"] < limit["application_s"]
            and s["study"] == lock["study"] and s["runtime"] == cfg["runtime"] and s["modes"] == list(MODES)
            and s["stages"] == list(stages) and s["residual_stream"] == list(rstream) and s["edges"] == list(map(list,edges))
            and s["stat_fields"] == list(STATS) and s["energy_fields"] == list(ENERGY)
            and s["measurement_sha256"] == digest(HERE/"MEASUREMENT.md") and s["lock_sha256"] == digest(HERE/"LAYERWISE_LOCK.json")
            and s["fixture_sha256"] == digest(HERE/"layerwise-cpu-fixture.json")
            and s["roles_available"] is False and s["hidden_or_vocab_vectors_persisted"] is False
            and s["held_wire_opened_after_admission"] is True and s["same_e200_wire_sha256"] == source["held_wire_sha256"]
            and s["source_receipt_sha256"] == cfg["source_receipt_sha256"] and set(s["record_sha256"]) == tags,
            "Blinded E214 run seal changed")
    admit = checked(path/"timing-admission.json",s["admission_sha256"])
    closure = lock["scaled_energy_closure_tolerance"]
    require(admit["go"] is True and admit["held_wire_opened"] is False and admit["roles_available"] is False
            and admit["limits"] == limit and set(admit["checkpoints"]) == tags and admit["full_mode_count"] == len(MODES)
            and 0 < admit["projected_all_in_s"] <= limit["max_projected_s"]
            and 0 < admit["peak_observed_device_bytes"] <= limit["allocator_cap_bytes"]
            and all(r["generated_canary"][k] is True for r in admit["checkpoints"].values()
                    for k in ("raw_logits_exact_all_ten","gathered_head_boundary_checked"))
            and all(0 <= r["maximum_scaled_energy_closure_error"] <= closure for r in admit["checkpoints"].values()),
            "Generated raw/logit/norm and timing checks failed")
    widths = {str(m["ceiling"]):(m["rows"]+cfg["batch"]-1)//cfg["batch"] for m in source["width_buckets"]}
    reports = {}
    for tag in tags:
        item = checked(path/f"private-{tag}.json",s["record_sha256"][tag])
        require(item["checkpoint"] == tag and item["adapter_sha256"] == models[tag]["adapter_sha256"]
                and item["held_wire_sha256"] == source["held_wire_sha256"] and item["embedding_invariant_all_ten"] is True
                and {w:r["batches"] for w,r in item["timing_by_width"].items()} == widths
                and 0 < max(item["peak"].values()) <= limit["allocator_cap_bytes"]
                and 0 <= item["maximum_scaled_energy_closure_error"] <= closure,
                "Blinded E214 model, elapsed topology or geometry changed")
        shape = scores(item["by_mode"],source)
        check_trace(item["blind"],shape,lock)
        reports[tag] = item
    return reports


def parity(now, previous):
    require(set(now) == set(previous), "E200/E214 parity roster differs")
    reports = {}
    for tag,item in now.items():
        reports[tag] = {}
        for m in MODES:
            rows = list(zip(item["by_mode"][m],previous[tag][m],strict=True))
            same_schema = all(all(a[j] == b[j] for j in ("id","context_tokens","target_tokens")) for a,b in rows)
            require(same_schema, "E200/E214 original target alignment changed")
            nll = [pack(">d", a["word_nll"]) == pack(">d", b["word_nll"]) for a,b in rows]
            greedy = [a["greedy_word"] == b["greedy_word"] and a["greedy_tokens"] == b["greedy_tokens"] for a,b in rows]
            reports[tag][m] = {"rows":len(rows), "raw_nll_mismatches":sum(not x for x in nll),
                               "greedy_mismatches":sum(not x for x in greedy)}
    entries = [r for per in reports.values() for r in per.values()]
    return {"passed":all(r["raw_nll_mismatches"] == r["greedy_mismatches"] == 0 for r in entries),
            "rows":sum(r["rows"] for r in entries), "by_checkpoint_and_mode":reports}


def oriented(records, roles, lock):
    values = []
    for row in records:
        role = roles[str(row["id"])]
        true, target = role["target_center"],role["target_neighbors"]
        centers = []
        for c in (true,INV[true]):
            captured = row["centers"][c]
            raw = np.asarray(captured["stages"],dtype=np.float64)
            order = [0,1,2,3,4,5,6] if target == "b" else [0,1,3,2,5,4,7]
            data = raw[:,order].copy()
            data[:,[0,2,3,4,5,6]] **= .5
            relative = data[:,0] / np.maximum(lock["relative_rms_anchor_floor"], data[:,6])
            centers.append((np.column_stack((data,relative)),np.asarray(captured["edges"],dtype=np.float64)))
        values.append(centers)
    return (np.asarray([[r[c][0] for r in values] for c in range(2)]),
            np.asarray([[r[c][1] for r in values] for c in range(2)]))


def conditional_intervals(data, lock):
    # All model/center/stage outcomes use exactly the same paired word draws.
    # data is [word, remaining dimensions]. Each component represents one word.
    draws = lock["conditional_bootstrap"]["draws"]
    rng = np.random.default_rng(lock["conditional_bootstrap"]["seed"])
    n = len(data)
    flat = data.reshape(n,-1)
    results = []
    for start in range(0,draws,128):
        indices = rng.integers(n,size=(min(128,draws-start), n))
        weights = np.stack([np.bincount(ii,minlength=n) for ii in indices])
        results.append(weights @ flat / n)
    by_draw = np.concatenate(results).reshape((draws,)+data.shape[1:])
    return np.quantile(by_draw,[.025,.975],axis=0),by_draw


def report_metrics(items, roles, lock):
    stages, rs, edges = topology(lock["layers"])
    tags = [key(a) for a in lock["checkpoints"]]
    data = [oriented(items[tag]["blind"],roles,lock) for tag in tags]
    measurements = np.stack([r[0] for r in data])  # checkpoint, center, word, stage, field
    increments = np.stack([r[1] for r in data])
    exceeded = measurements[...,0] > lock["word_rms_strict_threshold"]
    sample = np.stack((measurements[...,0],exceeded),axis=-1).transpose(2,0,1,3,4)
    bounds, draws = conditional_intervals(sample,lock)
    mean = measurements.mean(axis=2)
    prevalence = exceeded.mean(axis=2)
    energy = increments.mean(axis=2)
    by_model = {}
    for i,tag in enumerate(tags):
        by_model[tag] = {}
        for c,center in enumerate(NAMED_CENTERS):
            result = {}
            for j,name in enumerate(stages):
                result[name] = {**dict(zip(OUT_STATS,map(float,mean[i,c,j]),strict=True)),
                                "maximum_word_linf":float(measurements[i,c,:,j,1].max()),
                                "mean_rms_conditional_95":bounds[:,i,c,j,0].tolist(),
                                "fraction_above_word_rms_threshold":float(prevalence[i,c,j]),
                                "fraction_conditional_95":bounds[:,i,c,j,1].tolist()}
            first = next((name for name in rs if result[name]["fraction_above_word_rms_threshold"]
                          >= lock["cohort_fraction_inclusive_threshold"]),None)
            edge_tables = {}
            for j,(left,right,attention) in enumerate(edges):
                edge_tables[f"{left}->{right}"] = {**dict(zip(ENERGY,map(float,energy[i,c,j]),strict=True)),
                                                   "attention_output_gap_applicable":attention is not None}
            by_model[tag][center] = {"first_observed_practical_residual_stream_stage":first,
                                      "stages":result,"mean_word_energies":edge_tables}
    pair_bounds = np.quantile(draws[:,1]-draws[:,2],[.025,.975],axis=0)
    paired = {c:{name:{"mean_rms_difference_kam_minus_dot":float(mean[1,i,j,0]-mean[2,i,j,0]),
                       "conditional_95_by_paired_word":pair_bounds[:,i,j,0].tolist()}
                 for j,name in enumerate(stages)} for i,c in enumerate(NAMED_CENTERS)}
    return {"models":by_model,"matched_seed_731201_descriptive":paired,
            "fixed_thresholds":{"word_rms_strict":lock["word_rms_strict_threshold"],
                                "fraction_inclusive":lock["cohort_fraction_inclusive_threshold"]},
            "bootstrap":lock["conditional_bootstrap"]}


def grade(args):
    cfg,parent,lock,source,_,models = locked()
    previous = parent_records(args.e200_run,cfg,parent,lock,source,models)
    items = current_records(args.run,args.seal,cfg,lock,source,models)
    agreement = parity(items,previous)
    require(agreement["rows"] == source["rows"] * len(MODES) * len(lock["checkpoints"]), "Historical parity denominator differs")
    receipt = {"study":lock["study"],"source_words":source["rows"],"source_target_steps":source["target_tokens"],
               "e200_score_seal_sha256":lock["e200_score_seal_sha256"],"e214_score_seal_sha256":args.seal,
               "historical_scalar_parity":agreement,"aggregate_only":True,"fresh_generalization_claim":False,
               "causal_depth_claim":False,"vectors_and_per_label_histograms_exported":False}
    if not agreement["passed"]:
        print(write(args.output,{**receipt,"status":"stop-e200-exact-parity","roles_opened":False},sync=True))
        raise SystemExit(2)
    roles = checked(args.roles,source["group_map_sha256"])
    sort_roles(roles,source)
    print(write(args.output,{**receipt,"status":"descriptive-complete","roles_opened_after_seals_and_parity":True,
                             **report_metrics(items,roles,lock)},sync=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("e200-run","run","roles","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seal",required=True)
    grade(p.parse_args())
