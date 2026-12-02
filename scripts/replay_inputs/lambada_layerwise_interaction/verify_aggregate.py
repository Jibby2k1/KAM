"""Independent public E214 readback without model, source rows, or private traces."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
STATS = {"interaction_rms", "interaction_linf", "content_effect_rms_at_sham_slot",
         "content_effect_rms_at_real_slot", "slot_effect_rms_at_sham_content", "slot_effect_rms_at_real_content",
         "anchor_rms", "relative_interaction_rms", "maximum_word_linf", "mean_rms_conditional_95",
         "fraction_above_word_rms_threshold", "fraction_conditional_95"}
ENERGIES = {"increment_rms2", "signed_earlier_cross_term", "energy_change", "attention_output_gap_rms2",
            "attention_output_gap_applicable"}
SCOPE = ("true_center", "sham_center")
BASE = "0-untouched-pretrained"
KAM = "731201-lower_lr_kl05-kam"
DOT = "731201-lower_lr_kl05-dot"
UNITS = ("ingress", "attention_output", "post_attention", "native_exit", "post_hook_exit")
FINAL = ("final_norm_input", "final_norm_output")
HEX = re.compile("[0-9a-f]{64}\\Z")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fp(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path, pin=None):
    if pin is not None:
        check(fp(path) == pin, f"committed bytes differ for {path.name}")
    return json.loads(path.read_bytes())


def number(x):
    return type(x) in (float, int) and isfinite(x)


def interval(x, minimum=None, maximum=None):
    return isinstance(x, list) and len(x) == 2 and all(map(number, x)) and x[0] <= x[1] and (
        minimum is None or minimum <= x[0]) and (maximum is None or x[1] <= maximum)


def ancestors(pins):
    source = HERE / "source"
    index = {}
    for manifest, checksum in pins["manifest_sha256"].items():
        path = source / manifest
        check(fp(path) == checksum, "a signed source-only manifest differs")
        index[manifest] = checksum
        for line in path.read_text().splitlines():
            pinned, name = line.split("  ", 1)
            check(bool(HEX.fullmatch(pinned)) and Path(name).name == name and not name.startswith((".", "private-")),
                  "unsafe source manifest entry")
            if name in index:
                check(index[name] == pinned, "source manifest commitments conflict")
            index[name] = pinned
    check({p.name for p in source.iterdir()} == set(index) and len(index) == pins["source_only_file_count"]
          and all((source / name).is_file() and not (source / name).is_symlink()
                  and fp(source / name) == pin for name, pin in index.items()),
          "source-only package differs from protocol and ancestor manifest closure")
    for name, key in (("PROSPECTIVE.md", "prospective"), ("MEASUREMENT.md", "measurement"),
                      ("LAYERWISE_LOCK.json", "measurement_lock"), ("grade_layerwise.py", "grader_source"),
                      ("layerwise-cpu-fixture.json", "generated_fixture")):
        check(fp(source / name) == pins[key + "_sha256"], "independent E214 release commitment differs")
    lock = load(source / "LAYERWISE_LOCK.json")
    base = load(source / "source-receipt.json")
    registry = load(source / "checkpoints.json")["models"]
    fixture = load(source / "layerwise-cpu-fixture.json")
    check(lock["parent_protocol_sha256"] == pins["prospective_sha256"]
          and lock["e200_score_seal_sha256"] == pins["e200_score_seal_sha256"]
          and lock["layers"] == [0,1,3,7,14,15,21,23,27,31]
          and lock["checkpoints"] == [[0,"untouched","pretrained"],[731201,"lower_lr_kl05","kam"],[731201,"lower_lr_kl05","dot"]]
          and lock["use_final_norm_rescaling_arm"] is False
          and fixture["passed"] is True and fixture["device"] == "CPU"
          and fixture["native_wire_opened"] is False and fixture["native_weights_opened"] is False
          and fixture["exact_synthetic_energy_and_orientation"] is True
          and fixture["raw_parity_hard_stop_before_roles"] is True
          and fixture["lock_sha256"] == pins["measurement_lock_sha256"]
          and fixture["measurement_sha256"] == pins["measurement_sha256"],
          "measurement, prior scope, source threshold or CPU custody fixture differs")
    hooks = {tag: registry[tag]["training"].get("layers", []) for tag in (BASE,KAM,DOT)}
    check(hooks == {BASE:[], KAM:[7,15,23,31], DOT:[7,15,23,31]}
          and all(set(xs) <= set(lock["layers"]) for xs in hooks.values()),
          "the selected traced layers do not span all checkpoint-verified hook attachments")
    return lock,base,hooks


def topology(layers):
    names = ["embedding"]
    stream = ["embedding"]
    for layer in layers:
        layer_names = [f"layer_{layer:02}.{x}" for x in UNITS]
        names.extend(layer_names)
        stream.extend(x for x in layer_names if not x.endswith(".attention_output"))
    names.extend(FINAL)
    stream.extend(FINAL)
    return names,stream,list(zip(stream[:-1],stream[1:]))


def releases(pins, lock, src, hooks):
    row = load(HERE/"receipts"/"aggregate.json", pins["aggregate_sha256"])
    expected = {"aggregate_only","bootstrap","causal_depth_claim","e200_score_seal_sha256","e214_score_seal_sha256",
                "fixed_thresholds","fresh_generalization_claim","historical_scalar_parity","matched_seed_731201_descriptive",
                "models","roles_opened_after_seals_and_parity","source_target_steps","source_words","status","study",
                "vectors_and_per_label_histograms_exported"}
    check(set(row) == expected and row["status"] == "descriptive-complete" and row["study"] == lock["study"]
          and row["aggregate_only"] is True and row["roles_opened_after_seals_and_parity"] is True
          and not any(row[t] for t in ("causal_depth_claim","fresh_generalization_claim", "vectors_and_per_label_histograms_exported"))
          and all(row[stage+"_score_seal_sha256"] == pins[stage+"_score_seal_sha256"] for stage in ("e214","e200"))
          and row["source_words"] == src["rows"] == 256 and row["source_target_steps"] == src["target_tokens"] == 283
          and row["bootstrap"] == lock["conditional_bootstrap"] == {"draws":4096,"seed":214731}
          and row["fixed_thresholds"] == {"word_rms_strict":.01,"fraction_inclusive":.25}
          and lock["word_rms_strict_threshold"] == .01 and lock["cohort_fraction_inclusive_threshold"] == .25
          and set(row["models"]) == set(hooks) == {BASE,KAM,DOT},
          "unexpected exported field, cohort, confidence or custody scope")
    modes = {"full","local"} | {f"center_{c}_slot_{s}_content_{a}" for c in 'ab' for s in 'ab' for a in 'ab'}
    parity = row["historical_scalar_parity"]
    check(set(parity) == {"passed","rows","by_checkpoint_and_mode"} and parity["passed"] is True
          and set(parity["by_checkpoint_and_mode"]) == {BASE,KAM,DOT},
          "earlier run parity seal does not cover the three fixed checkpoints")
    covered = 0
    for t, measures in parity["by_checkpoint_and_mode"].items():
        check(set(measures) == modes,"historical parity record omitted a registered mode")
        for cell in measures.values():
            check(cell == {"rows":256,"raw_nll_mismatches":0,"greedy_mismatches":0},
                  "historical strict NLL/greedy comparison reports a mismatch")
            covered += cell["rows"]
    check(covered == parity["rows"] == 7680,"earlier run parity aggregate denominator differs")
    return row


def counts_and_energies(row,lock,hooks):
    stages,stream,edges=topology(lock["layers"])
    edge_keys={f"{a}->{b}" for a,b in edges}
    total = rcount = 0
    largest = 0.
    signatures = {}
    for model,views in row["models"].items():
        check(set(views) == set(SCOPE),"missing orientation aggregate")
        signatures[model] = {}
        for center,item in views.items():
            check(set(item) == {"first_observed_practical_residual_stream_stage","mean_word_energies","stages"}
                  and set(item["stages"]) == set(stages) and set(item["mean_word_energies"]) == edge_keys,
                  "unknown aggregate field or missing frozen boundary")
            table=item["stages"]
            for t,x in table.items():
                frac=x["fraction_above_word_rms_threshold"]
                check(set(x)==STATS and all(number(z) and z>=0 for k,z in x.items() if not k.endswith("_95"))
                      and interval(x["mean_rms_conditional_95"],0)
                      and interval(x["fraction_conditional_95"],0,1)
                      and 0<=frac<=1 and frac*256==int(frac*256)
                      and x["interaction_rms"]<=x["interaction_linf"]<=x["maximum_word_linf"]
                      and x["interaction_rms"]>=.01*frac,"stage aggregate violates RMS, maximum or count bounds")
                total += 1
            check(all(table["embedding"][k]==0 for k in STATS if k not in {"anchor_rms",
                     "mean_rms_conditional_95","fraction_conditional_95"})
                  and table["embedding"]["mean_rms_conditional_95"]==table["embedding"]["fraction_conditional_95"]==[0.,0.],
                  "untouched common embedding interaction or geometry is not identically zero")
            chosen = next((name for name in stream if table[name]["fraction_above_word_rms_threshold"]>=.25),None)
            check(chosen==item["first_observed_practical_residual_stream_stage"]=="layer_07.ingress",
                  "first observed practical crossing differs from independent policy")
            meansq = 0.
            for a,b in edges:
                cand=item["mean_word_energies"][f"{a}->{b}"]
                uses = a.endswith(".ingress") and b.endswith(".post_attention")
                check(set(cand)==ENERGIES and cand["attention_output_gap_applicable"] is uses
                      and all(number(v) for k,v in cand.items() if k!="attention_output_gap_applicable")
                      and cand["increment_rms2"]>=0 and cand["attention_output_gap_rms2"]>=0
                      and (uses or cand["attention_output_gap_rms2"]==0),"invalid energy scope or sign")
                delta=cand["energy_change"]
                closure=abs(delta-cand["increment_rms2"]-cand["signed_earlier_cross_term"])
                largest=max(closure,largest)
                meansq+=delta
                bound=lock["scaled_energy_closure_tolerance"]*max(1.,abs(meansq))
                x=table[b]
                # Mean square reconstructed by telescoping. Mean of RMS is
                # reported separately, so Jensen and the maximum give bounds.
                check(closure<=bound and x["interaction_rms"]**2-bound<=meansq
                      <=x["interaction_rms"]*x["maximum_word_linf"]+bound,
                      "independent energy identity or telescoped moment bound failed")
                if a.endswith(".native_exit") and b.endswith(".post_hook_exit") and int(a[6:8]) not in hooks[model]:
                    check(table[a]==table[b] and cand["increment_rms2"]==delta==0.,
                          "non-attachment or untouched hook position changed")
                if ((a=="embedding" and b=="layer_00.ingress") or
                    (a.endswith(".post_hook_exit") and b.endswith(".ingress") and int(b[6:8])==int(a[6:8])+1)
                    or (a=="layer_31.post_hook_exit" and b==FINAL[0])):
                    check(table[a]==table[b] and cand["increment_rms2"]==delta==0.,
                          "same residual carrier was not exact across an immediate alias boundary")
                rcount += 1
            signatures[model][center] = {"first":chosen,"count_at_first":int(256*table[chosen]["fraction_above_word_rms_threshold"]),
                    "first_rms":table[chosen]["interaction_rms"],"layer0_post_attention_rms":table["layer_00.post_attention"]["interaction_rms"],
                    "norm_input":table[FINAL[0]]["interaction_rms"],"norm_output":table[FINAL[1]]["interaction_rms"],
                    "relative_norm_input":table[FINAL[0]]["relative_interaction_rms"],
                    "relative_norm_output":table[FINAL[1]]["relative_interaction_rms"]}
    for center in SCOPE:
        for name in stages[:stages.index("layer_07.post_hook_exit")]:
            c=[row["models"][m][center]["stages"][name] for m in (BASE,KAM,DOT)]
            check(c[0]==c[1]==c[2],"shared backbone prefix differs before the first actual adapter")
    paired=row["matched_seed_731201_descriptive"]
    check(set(paired)==set(SCOPE),"matched seed table omits a center")
    nn=0
    for c,tables in paired.items():
        check(set(tables)==set(stages),"paired depth roster differs")
        for k,z in tables.items():
            expected=row["models"][KAM][c]["stages"][k]["interaction_rms"]-row["models"][DOT][c]["stages"][k]["interaction_rms"]
            check(set(z)=={"mean_rms_difference_kam_minus_dot","conditional_95_by_paired_word"}
                  and z["mean_rms_difference_kam_minus_dot"]==expected
                  and interval(z["conditional_95_by_paired_word"]), "paired signed point does not agree with model aggregates")
            nn+=1
    check((total,rcount,nn)==(318,252,106),"stage, edge, or matched denominator differs")
    return signatures,{"stage_cells":total,"adjacent_energy_cells":rcount,"paired_stage_cells":nn,
                       "observed_stages":len(stages),"residual_stream_stages":len(stream),
                       "largest_aggregate_energy_closure_abs":largest}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    pins=load(HERE/"RELEASE_PINS.json")
    lock,source,hooks=ancestors(pins)
    report=releases(pins,lock,source,hooks)
    main_fields,checks=counts_and_energies(report,lock,hooks)
    summary={"verified":True,"aggregate_sha256":pins["aggregate_sha256"],
             "original_historical_row_parity_attested":True,"original_historical_rows":7680,
             "independent_raw_or_bootstrap_recomputation":False,"original_fixture_and_source_manifest_verified":True,
             "checkpoint_verified_attach_indices":hooks,"generated_source_checks_only":True,
             "source_role_or_tensor_files_opened":False,"checks":checks,"main_outcomes":main_fields}
    compact=json.dumps(summary,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x") as target:
            target.write(compact)
    print("E214 aggregate-only independent audit passed",sha256(compact.encode()).hexdigest())


if __name__ == "__main__":
    main()
