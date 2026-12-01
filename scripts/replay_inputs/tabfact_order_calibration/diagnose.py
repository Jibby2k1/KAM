"""Frozen component-only and separate-score stages for E159."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
from math import fsum, isfinite
import json
import os
from pathlib import Path
import re
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = (731201, 731211, 731221)
BASE = "0-untouched-pretrained"
CHECKPOINTS = (BASE, *(f"{s}-lower_lr_kl05-{kind}" for s in SEEDS for kind in ("kam", "dot")))
HEX = re.compile(r"[0-9a-f]{64}\Z")
PHASES = ("fit", "calibration", "held")
POLICIES = ("raw_first", "corrected_single", "selective", "pooled_reference")


def ensure(value, failure):
    if not value:
        raise ValueError(failure)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write(path, obj):
    raw = json_bytes(obj)
    with path.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def load(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        ensure(sha256(raw).hexdigest() == expected, "Pinned bytes differ for " + path.name)
    return json.loads(raw)


def registered():
    anchor = load(HERE / "execution-lock.json")
    ensure(anchor["frozen_before_individual_score_or_gold_access"], "No prospective E159 lock")
    for path, expected in anchor["source_sha256"].items():
        ensure(digest(HERE / path) == expected, "Source or protocol changed")
    return load(HERE / "protocol.json")


def authenticate(work, run, source, reference, cfg):
    terminal = load(run / "terminal.json", cfg["terminal_sha256"])
    ensure(terminal["protocol_sha256"] == cfg["e149_protocol_sha256"] and terminal["status"] == "complete"
           and terminal["benchmark_prompts_deserialized"] is True and terminal["completed_models"] == 7
           and set(terminal["outputs"]) == set(CHECKPOINTS), "E149 terminal no longer binds all seven models")
    clock = load(run / "timing-admission.json", cfg["timing_admission_sha256"])
    ensure(clock["go"] is True and terminal["admission_sha256"] == cfg["timing_admission_sha256"],
           "E149 resource condition differs")
    original = load(source / "source-seal.json", cfg["e149_source_seal_sha256"])
    historical = load(source / "protocol.json", cfg["e149_protocol_sha256"])
    pins = load(source / "checkpoints.json", cfg["e149_checkpoints_sha256"])
    scoring = load(reference / "scorer-seal.json", cfg["scorer_seal_sha256"])
    ensure(scoring["separate_gold_sha256"] == original["gold_sha256"] == cfg["gold_sha256"]
           and scoring["qualified_rows"] == historical["official"]["released_n"] == cfg["release_rows"]
           and historical["official"]["legacy_n"] == cfg["historical_claims"]
           and historical["official"]["analysis_components"] == cfg["components"], "Original source or scoring scope differs")
    for tag, auth in terminal["outputs"].items():
        ensure(digest(run / f"output-{tag}.json") == auth and tag in pins["models"],
               "Private score output SHA-256 differs")
    work.mkdir(mode=0o700)
    write(work / "source-authentication.json", {
        "terminal_sha256": cfg["terminal_sha256"], "e149_source_seal_sha256": cfg["e149_source_seal_sha256"],
        "scorer_seal_sha256": cfg["scorer_seal_sha256"], "seven_output_sha256": terminal["outputs"],
        "adaptation_sha256": {tag: pins["models"][tag]["adapter_sha256"] for tag in CHECKPOINTS},
        "individual_model_rows_opened": False, "gold_opened": False,
    })
    print("Authenticated the seven E149 byte commitments before individual row access.")


def authentic(work, cfg):
    auth = load(work / "source-authentication.json")
    ensure(auth["terminal_sha256"] == cfg["terminal_sha256"] and
           auth["scorer_seal_sha256"] == cfg["scorer_seal_sha256"] and
           auth["e149_source_seal_sha256"] == cfg["e149_source_seal_sha256"] and
           set(auth["seven_output_sha256"]) == set(CHECKPOINTS), "Missing seven authenticated seals")
    return auth


def split_groups(rows, cfg):
    eligible = {r["component"] for r in rows.values() if r["legacy_row"]}
    ensure(len(eligible) == cfg["components"], "Exactly 292 original source components required")
    keys = sorted(eligible, key=lambda c: (sha256((cfg["split_salt"] + ":" + c).encode()).digest(), c))
    split = {}
    cursor = 0
    for phase in PHASES:
        n = cfg["phase_components"][phase]
        split[phase] = keys[cursor:cursor+n]
        cursor += n
    ensure(cursor == len(keys), "Frozen component counts do not account for all sources")
    return split


def project(work, reference, cfg):
    authentic(work, cfg)
    # Scorer-custodian role. The file contains labels, but this entrypoint
    # uses no label values and emits only identities and component membership.
    records = load(reference / "gold.json", cfg["gold_sha256"])
    ensure(len(records) == cfg["release_rows"] and all(HEX.fullmatch(r) for r in records),
           "Unexpected source projection population")
    rows = {r: {"component": meta["component"], "legacy_row": meta["legacy_row"]} for r, meta in records.items()}
    ensure(all(HEX.fullmatch(r["component"]) and type(r["legacy_row"]) is bool for r in rows.values())
           and sum(o["legacy_row"] for o in rows.values()) == cfg["historical_claims"],
           "Unexpected historical membership or group hash")
    groups = split_groups(rows, cfg)
    projection = write(work / "private-components.json", rows)
    selected = {c: group for group, ids in groups.items() for c in ids}
    counts = Counter(selected[r["component"]] for r in rows.values() if r["legacy_row"])
    components = write(work / "private-split.json", groups)
    write(work / "split-seal.json", {"private_component_projection_sha256": projection,
          "private_split_membership_sha256": components, "phase_claim_counts": dict(counts),
          "phase_component_counts": cfg["phase_components"], "source_gold_sha256": cfg["gold_sha256"],
          "protocol_sha256": digest(HERE / "protocol.json"), "label_field_exported": False,
          "any_model_individual_rows_accessed_before_split": False})
    print("Sealed fixed component assignment and stripped label projection.")


def get_split(work, cfg):
    commitment = load(work / "split-seal.json")
    ensure(commitment["label_field_exported"] is False and commitment["source_gold_sha256"] == cfg["gold_sha256"]
           and commitment["phase_component_counts"] == cfg["phase_components"]
           and commitment["protocol_sha256"] == digest(HERE / "protocol.json"),
           "Unsealed group assignment")
    projection = load(work / "private-components.json", commitment["private_component_projection_sha256"])
    grouping = load(work / "private-split.json", commitment["private_split_membership_sha256"])
    ensure(split_groups(projection, cfg) == grouping, "Projected component membership changed")
    ids = {phase: [] for phase in PHASES}
    components = {phase: [] for phase in PHASES}
    pointers = {g: p for p, gs in grouping.items() for g in gs}
    for r, v in projection.items():
        ensure(set(v) == {"component", "legacy_row"}, "Label-like field in prepared projection")
        if v["legacy_row"]:
            phase = pointers[v["component"]]
            ids[phase].append(r)
            components[phase].append(v["component"])
    ensure({p: len(ids[p]) for p in PHASES} == commitment["phase_claim_counts"],
           "Projected claim counts changed")
    return projection, ids, components


def margins(raw):
    ensure(len(raw) == 2 and all(len(v) == 2 and all(type(x) in (int,float) and isfinite(x) for x in v)
                                for v in raw), "Invalid aligned binary logits")
    a, b = raw[0][0] - raw[0][1], raw[1][1] - raw[1][0]
    return a, b, fsum((a, b)) / 2.0


def load_scores(run, auth, projection):
    result = {}
    for tag in CHECKPOINTS:
        z = load(run / f"output-{tag}.json", auth["seven_output_sha256"][tag])
        ensure(z["checkpoint"] == tag and z["source_seal_sha256"] == auth["e149_source_seal_sha256"]
               and z["archive_adapter_sha256"] == auth["adaptation_sha256"][tag]
               and z["runtime_gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
               and len(z["timing_s"]) == 999, "E149 model/source semantics not preserved")
        values = z["logits_by_pair"]
        ensure(list(values) == list(projection), "Exactly one common frozen E149 row order required")
        result[tag] = values
    return result


def fit_bias_and_guard(fit_rows, calibration_rows, components, cfg):
    bias = median([(a - b) / 2. for a, b, _ in fit_rows])
    maxima = {}
    for (a, _, m), part in zip(calibration_rows, components, strict=True):
        residual = abs((a-bias)-m)
        maxima[part] = max(maxima.get(part, 0.), residual)
    n = len(maxima)
    rank = ((n + 1) * cfg["component_calibration_numerator"] +
            cfg["component_calibration_denominator"] - 1) // cfg["component_calibration_denominator"]
    ensure(n == cfg["phase_components"]["calibration"] and rank == cfg["required_rank"] <= n,
           "Finite threshold rank differs")
    threshold = sorted(maxima.values())[rank - 1]
    return {"bias": bias, "threshold": threshold, "component_rank": rank,
            "calibration_components_exceeding_threshold": sum(v > threshold for v in maxima.values())}


def decisions(a, m, bias, threshold):
    corrected = a - bias
    accepted = abs(corrected) > threshold
    selected = corrected if accepted else m
    return (int(np.sign(a)), int(np.sign(corrected)), int(np.sign(selected)), int(np.sign(m)), accepted,
            abs(corrected-m) > threshold)


def predict(work, run, cfg):
    auth = authentic(work, cfg)
    projection, ids, components = get_split(work, cfg)
    raw = load_scores(run, auth, projection)
    policy = {}
    for tag in CHECKPOINTS:
        prepared = [margins(raw[tag][r]) for r in ids["fit"]]
        calibrate = [margins(raw[tag][r]) for r in ids["calibration"]]
        policy[tag] = fit_bias_and_guard(prepared, calibrate, components["calibration"], cfg)
    policies = write(work / "sealed-policies.json", policy)
    score = {}
    for tag in CHECKPOINTS:
        p = policy[tag]
        score[tag] = []
        for r in ids["held"]:
            a, _, m = margins(raw[tag][r])
            score[tag].append(decisions(a, m, p["bias"], p["threshold"]))
    held = write(work / "private-held-decisions.json", score)
    write(work / "prediction-seal.json", {"policy_sha256": policies, "private_held_decision_sha256": held,
          "split_seal_sha256": digest(work / "split-seal.json"), "protocol_sha256": digest(HERE / "protocol.json"),
          "source_authentication_sha256": digest(work / "source-authentication.json"),
          "fit_or_calibration_uses_gold": False, "prediction_process_opened_gold": False,
          "policy_frozen_before_constructing_held_decisions": True})
    print("Sealed label-free policies before held decisions and gold.")


def limits(draws):
    return [float(q) for q in np.quantile(draws, (.025, .975))]


def metric_summary(numerators, down, mtx, cdraw, sd):
    per_component = numerators[mtx]
    pooled = per_component.sum((0,1)) / (len(mtx) * down.sum())
    denom_draw = down[cdraw].sum(1)
    numer = per_component[sd[:,:,None], cdraw[:,None,:], :].sum((1,2))
    rates = numer / (denom_draw[:,None] * sd.shape[1])
    return pooled, rates


def grade(work, reference, cfg):
    auth = authentic(work, cfg)
    _, ids, components = get_split(work, cfg)
    seal = load(work / "prediction-seal.json")
    ensure(seal["protocol_sha256"] == digest(HERE / "protocol.json") and
           seal["split_seal_sha256"] == digest(work / "split-seal.json") and
           seal["source_authentication_sha256"] == digest(work / "source-authentication.json") and
           seal["fit_or_calibration_uses_gold"] is False and seal["prediction_process_opened_gold"] is False and
           seal["policy_frozen_before_constructing_held_decisions"], "Complete model-side seal required")
    policy = load(work / "sealed-policies.json", seal["policy_sha256"])
    actions = load(work / "private-held-decisions.json", seal["private_held_decision_sha256"])
    ensure(set(policy) == set(actions) == set(auth["seven_output_sha256"]), "Partial or mismatched held assignments")
    # Gold is opened only in the independent grade phase after policy and outcomes checks.
    gold = load(reference / "gold.json", cfg["gold_sha256"])
    labels = np.array([gold[r]["label"] for r in ids["held"]])
    ensure(set(labels) == {0,1}, "Unexpected gold labels")
    truth = 2*labels-1
    group, back, count = np.unique(np.asarray(components["held"]), return_inverse=True, return_counts=True)
    n = len(truth)
    ensure(len(group) == cfg["phase_components"]["held"], "Held components changed")
    vectors = []
    by_model = {}
    for tag in CHECKPOINTS:
        arr = np.asarray(actions[tag], dtype=int)
        ensure(arr.shape == (n, 6) and set(np.unique(arr[:,:4])) <= {-1,0,1} and
               set(np.unique(arr[:,4:])) <= {0,1}, "Sealed decisions not full aligned signs")
        good = arr[:,:4] == truth[:,None]
        disagreement = arr[:,:4] != arr[:,3:4]
        delta = good.astype(int) - good[:,3:4]
        eligible = np.stack((np.ones(n, dtype=int), np.ones(n, dtype=int), arr[:,4], np.zeros(n,dtype=int)), axis=1)
        rates = np.stack((eligible, disagreement, delta), axis=-1).reshape(n, 12)
        cells = np.zeros((len(group), 12),dtype=float)
        np.add.at(cells, back, rates)
        vectors.append(cells)
        reference_tie = arr[:,3] == 0
        policies = {}
        for i,key in enumerate(POLICIES):
            yhat = arr[:,i]
            policies[key] = {"one_view": int(eligible[:,i].sum()),
                "fraction_all_views_saved": float(eligible[:,i].sum()/(2*n)),
                "decision_or_tie_disagreements": int(disagreement[:,i].sum()),
                "tie_status_changes": int(((yhat==0) != reference_tie).sum()),
                "reference_ties": int(reference_tie.sum()), "policy_ties": int((yhat==0).sum()),
                "exact": int(good[:,i].sum()), "n": n,
                "entailed_exact": int(good[labels==1,i].sum()), "entailed_n": int((labels==1).sum()),
                "refuted_exact": int(good[labels==0,i].sum()), "refuted_n": int((labels==0).sum())}
        p = policy[tag]
        by_model[tag] = {**p, "held_residual_exceedance_claims": int(arr[:,5].sum()),
                         "held_residual_exceedance_components": len(set(back[arr[:,5].astype(bool)])),
                         "policies": policies}

    numerators = np.asarray(vectors)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    nd = cfg["bootstrap_draws"]
    cd = rng.integers(0,len(group),size=(nd,len(group)))
    shared_seed_draw = rng.integers(0,3,size=(nd,3))
    single = np.zeros((nd,1),dtype=int)
    groups = {tag: [i] for i,tag in enumerate(CHECKPOINTS)}
    groups.update({f"{kind}_three_seeds": [CHECKPOINTS.index(f"{s}-lower_lr_kl05-{kind}") for s in SEEDS]
                   for kind in ("kam","dot")})
    g = cfg["gate"]
    report = {}
    boots = {}
    for name, members in groups.items():
        point, draws = metric_summary(numerators, count, members, cd,
                                      shared_seed_draw if len(members)==3 else single)
        out = {}
        for p,name_pol in enumerate(POLICIES):
            k = p*3
            saved, disagreement, accuracy = (float(x) for x in point[k:k+3])
            low, high = limits(draws[:,k+2])
            gate = (saved >= g["single_view_accepted_min"] and
                    disagreement <= g["reference_sign_disagreement_max"] and
                    min(accuracy,low) >= g["accuracy_delta_point_and_conditional_lower_min"])
            out[name_pol] = {"one_view_rate": saved, "fraction_all_views_saved": saved/2.,
                 "decision_or_tie_disagreement": disagreement, "accuracy_delta_from_pooled": accuracy,
                 "conditional_accuracy_delta_95": [low,high],
                 "conditional_one_view_95": limits(draws[:,k]),
                 "conditional_sign_disagreement_95": limits(draws[:,k+1]),
                 "practical_selective_gate": bool(gate) if name_pol=="selective" else None}
        report[name] = out
        boots[name] = (point, draws)
    a,b=(boots[name] for name in ("kam_three_seeds","dot_three_seeds"))
    comparison = {label: {"difference_kam_minus_dot": float(a[0][i]-b[0][i]),
                         "paired_crossed_95": limits(a[1][:,i]-b[1][:,i])}
                  for label,i in (("one_view_rate",6),("decision_disagreement",7),("accuracy_delta_from_pooled",8))}
    split = load(work / "split-seal.json")
    result = {"study": cfg["study"], "source_job": cfg["source_e149_job"], "historical_claims": cfg["historical_claims"],
        "split_component_counts": cfg["phase_components"], "split_claim_counts": split["phase_claim_counts"],
        "source_terminal_sha256": cfg["terminal_sha256"], "split_sha256": digest(work/"split-seal.json"),
        "prediction_seal_sha256": digest(work/"prediction-seal.json"), "execution_lock_sha256": digest(HERE/"execution-lock.json"),
        "calibration_component_rank": cfg["required_rank"], "bootstrap_seed": cfg["bootstrap_seed"],
        "bootstrap_draws": nd, "by_checkpoint": by_model, "conditional_policies": report,
        "paired_crossed_selective_effects": comparison, "view_count_only_no_hardware_latency": True,
        "gold_joined_after_label_free_policies_and_predictions_were_sealed": True}
    print("Count-only aggregate SHA-256", write(work / "aggregate.json", result))


def fixture():
    assert margins(((8.,5.), (1.,6.))) == (3.,5.,4.)
    assert decisions(3.,4.,1.,2.)[:5] == (1,1,1,1,False)
    assert decisions(3.1,4.,1.,2.)[:5] == (1,1,1,1,True)
    assert decisions(0.,0.,1.,2.)[:5] == (0,-1,0,0,False)
    tiny = {"phase_components": {"calibration": 64}, "component_calibration_numerator": 95,
            "component_calibration_denominator": 100, "required_rank": 62}
    groups = list(range(64)) + [2]
    fixed = fit_bias_and_guard([(1.,-1.,0.)], [(1.+s,0.,0.) for s in list(range(64))+[50]],groups,tiny)
    assert fixed == {"bias": 1., "threshold": 61., "component_rank": 62,
                     "calibration_components_exceeding_threshold": 2}
    t = np.asarray([[[0,0,0], [2,0,2]], [[0,0,0], [2,0,2]], [[0,0,0], [2,0,2]]])
    rate, resamp = metric_summary(t,np.asarray([1,2]),[0,1,2],np.asarray([[0,1],[1,1]]),
                                  np.asarray([[0,1,2],[2,1,1]]))
    assert np.allclose(rate,[2/3,0.,2/3]) and np.allclose(resamp[1],[1.,0.,1.])
    print("Generated ranking, boundary tie, max-residual rank and crossed component fixture passed.")


if __name__=="__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("authenticate","project","predict","grade","fixture"), required=True)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--reference",type=Path)
    args = parser.parse_args()
    if args.phase == "fixture":
        fixture()
    else:
        cfg = registered()
        if args.phase == "authenticate":
            authenticate(args.work,args.run,args.source,args.reference,cfg)
        elif args.phase == "project":
            project(args.work,args.reference,cfg)
        elif args.phase == "predict":
            ensure(args.reference is None, "Prediction process cannot receive a gold path")
            predict(args.work,args.run,cfg)
        else:
            grade(args.work,args.reference,cfg)
