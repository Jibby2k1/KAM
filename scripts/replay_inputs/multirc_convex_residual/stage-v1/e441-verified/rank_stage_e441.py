"""E441 fit-only selection and independent full-inventory blind rank releases."""
from argparse import ArgumentParser
from io import BytesIO
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from custody_e441 import (CAP, E5_REVISION, E437_LABELS, FEATURE_ROSTER, HELD, HERE, LABEL_ROSTER,
                          LEXICAL, LEXICAL_ROSTER, PROTOCOL, RANK_STUDY, SCOPES, TRAIN,
                          ensure_dir, handoff, safe, token_metadata)
from e424_features import Corpus, Scope, feature_arrays, lexical_arrays
from e424_io import Stop, digest, encode, fresh_owner, lines, need, pin, read_bytes, stage_lock, write_new
from e424_model import model_arrays, update_tape
from model_e441 import FITTED, SCHEDULE, WEIGHTS, arms, choose, fit_models, score


MANIFEST = "E441_STAGE.sha256"
STAGE_FILES = {"PROSPECTIVE_E441.md", "custody_e441.py", "lexical_e441.py", "model_e441.py",
               "rank_stage_e441.py", "e424_io.py", "e424_model.py", "e424_features.py",
               "export_finqa_role_labels.py", "grade_e441.py", "fixture_e441.py",
               "GENERATED_E441.safe.json", "README.md"}
INHERITED = {
    "e424_model.py": "4dc0245ec19cfa3f0d3671b6e63cd732457b0f17c3c2b192693f3bbf8fd43f4f",
    "e424_io.py": "d0980aa7f0aa9f14e6f0cb96f4454979ca39e0967afc56f3112dd078f6569841",
    "e424_features.py": "ad4597a8d43b37a2d61a81533665e7c666fa207e3b375cf66f11bf52e945193b",
}
METRIC_KEYS = {"map", "complete5", "positive_nll"}


def verify_stage(expected):
    members = stage_lock(HERE, MANIFEST, expected, STAGE_FILES)
    need(members["PROSPECTIVE_E441.md"] == PROTOCOL and all(members[k] == v for k, v in INHERITED.items()),
         "e441-stage-protocol-or-inheritance")


def owner_labels(role, folder, source, shape, offsets):
    ensure_dir(folder, LABEL_ROSTER)
    wanted = source["support_pins"][role]["support_receipt_sha256"]
    label = safe(folder / "owner-labels.safe.json", wanted)
    need(set(label) == {"study", "role", "blind_input_sha256", "labels_sha256", "questions", "components"}
         and label["study"] == E437_LABELS and label["role"] == role and label["blind_input_sha256"] == shape["blind_sha256"]
         and (label["questions"], label["components"]) == (shape["questions"], shape["components"]),
         "exact-e437-support-receipt")
    raw = read_bytes(folder / "role-labels.private.jsonl", label["labels_sha256"], 16 * 1024**2)
    groups, sets = [], []
    for ordinal, entry in enumerate(lines(raw, shape["questions"])):
        need(type(entry) is dict and set(entry) == {"ordinal", "component", "support_ordinals"}
             and type(entry["ordinal"]) is int and entry["ordinal"] == ordinal and pin(entry["component"]),
             "owner-label-ordinal-or-group-bind")
        chosen = entry["support_ordinals"]
        width = offsets[ordinal + 1] - offsets[ordinal]
        need(type(chosen) is list and chosen and all(type(x) is int and 0 <= x < width for x in chosen)
             and chosen == sorted(set(chosen)), "owner-local-support-set")
        groups.append(entry["component"])
        sets.append(tuple(chosen))
    need(len(set(groups)) == shape["components"], "owner-original-component-census")
    return tuple(groups), tuple(sets), wanted


def read_numeric(role, inputs, source, source_pin):
    shape = source["roles"][role]
    token = token_metadata(role, inputs["tokens"], inputs["token_sha256"], source, source_pin)
    ensure_dir(inputs["features"], FEATURE_ROSTER)
    f = safe(inputs["features"] / "encoding.safe.json", inputs["encoding_sha256"])
    ensure_dir(inputs["lexical"], LEXICAL_ROSTER)
    lx = safe(inputs["lexical"] / "lexical-receipt.safe.json", inputs["lexical_sha256"])
    need(f["study"] == "kam-finqa-frozen-e5-encoded-e419-v2" and f["role"] == role
         and f["source_receipt_sha256"] == inputs["token_sha256"] and f["encoder_revision"] == E5_REVISION
         and f["input_token_sha256"] == token["tokens_sha256"] and f["dimension"] == SCHEDULE.dimension
         and f["dtype"] == "FP32" and f["native_ranked_or_any_labels_opened"] is False
         and lx["study"] == LEXICAL and lx["role"] == role and lx["protocol_sha256"] == PROTOCOL
         and lx["source_safe_sha256"] == source_pin and lx["blind_input_sha256"] == token["blind_input_sha256"]
         and lx["tokens_sha256"] == token["tokens_sha256"] and lx["token_receipt_sha256"] == inputs["token_sha256"]
         and lx["implementation_sha256"] == digest((HERE/"lexical_e441.py").read_bytes())
         and lx["gold_or_model_scores_opened"] is False and lx["occurrence_geometry_exact"] is True
         and lx["questions"] == shape["questions"] and lx["candidate_instances"] == shape["candidate_instances"],
         "held-role-feature-lexical-token-cas")
    scope = Scope(role, source_pin, shape["blind_sha256"], shape["questions"],
                  shape["components"] if role in TRAIN else None, candidates=shape["candidate_instances"])
    qref, kref, types, offsets, nquery, nkey = lexical_arrays(
        read_bytes(inputs["tokens"] / "tokens.private.npz", token["tokens_sha256"], CAP), token, scope)
    need(not np.any(types), "only-untagged-paper-sentence-candidates")
    q, k = feature_arrays(read_bytes(inputs["features"] / "features.private.npz", f["features_sha256"], CAP),
                          SCHEDULE.dimension, nquery, nkey)
    with np.load(BytesIO(read_bytes(inputs["lexical"] / "lexical.private.npz", lx["scores_sha256"], CAP)),
                 allow_pickle=False) as z:
        need(set(z.files) == {"scores", "candidate_indptr"} and z["candidate_indptr"].dtype == np.int64
             and np.array_equal(z["candidate_indptr"], offsets), "stock-lexical-same-occurrence-order")
        lexical = z["scores"]
    need(lexical.dtype == np.float64 and lexical.shape == (len(kref),) and np.isfinite(lexical).all()
         and (lexical >= 0).all(), "stock-lexical-finite-numeric-geometry")
    role_pins = {"token_receipt_sha256": inputs["token_sha256"], "encoding_receipt_sha256": inputs["encoding_sha256"],
                 "lexical_receipt_sha256": inputs["lexical_sha256"], "tokens_sha256": token["tokens_sha256"],
                 "features_sha256": f["features_sha256"], "lexical_scores_sha256": lx["scores_sha256"],
                 "source_safe_sha256": source_pin, "blind_input_sha256": token["blind_input_sha256"]}
    if role in TRAIN:
        groups, supports, label_pin = owner_labels(role, inputs["labels"], source, shape, offsets)
        role_pins["owner_label_receipt_sha256"] = label_pin
    else:
        need("labels" not in inputs, "blind-assessment-labelled-path-provided")
        groups, supports = None, None
        for i in range(0, shape["questions"], 2):
            a, b, c = offsets[i:i+3]
            need(np.array_equal(kref[a:b], kref[b:c]), "native-twin-shared-candidate-coordinates")
    return Corpus(scope, q, k, qref, kref, types, offsets, groups, supports, role_pins), lexical


def numeric_archive(slots):
    data = BytesIO()
    np.savez(data, **slots)
    return data.getvalue()


def state_name(arm, seed):
    return f"{arm}-{seed}.npz"


def save_selection(path, source_pin, stage_pin, fits, roles, device, wall, schedule=SCHEDULE):
    notes, checkpoints = fits
    expected = [(a,s) for a in FITTED for s in schedule.seeds]
    need(list(checkpoints) == expected, "fitted-state-complete-roster")
    fresh_owner(path)
    model_path = path / "checkpoints"
    model_path.mkdir(mode=0o700)
    states = []
    for (arm, seed), state in checkpoints.items():
        name = state_name(arm, seed)
        state_pin = write_new(model_path / name, numeric_archive(state))
        states.append({"arm": arm, "seed": seed, "filename": name, "sha256": state_pin})
    receipt = {"study": RANK_STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
               "e437_handoff_sha256": source_pin, "device_type": device, "fit_application_s": wall,
               "native_development_or_test_opened": False, "fit_and_tuning_artifacts": roles,
               "checkpoints": states, **notes}
    return write_new(path / "selection.safe.json", encode(receipt))


def metrics_valid(r):
    return (all(type(r[key]) in (float, int) and math.isfinite(r[key]) for key in METRIC_KEYS)
            and 0. <= r["map"] <= 1. and 0. <= r["complete5"] <= 1. and r["positive_nll"] >= -1e-12)


def validate_selection(receipt, source, source_pin, stage, schedule=SCHEDULE, *, check_roster=True):
    want = {"seeds": list(schedule.seeds), "rates": list(schedule.rates), "ages": list(schedule.ages),
            "rank": schedule.rank, "batch": schedule.batch, "feature_width": schedule.dimension}
    need(receipt["study"] == RANK_STUDY and receipt["protocol_sha256"] == PROTOCOL and receipt["stage_sha256"] == stage
         and receipt["e437_handoff_sha256"] == source_pin and receipt["schedule"] == want
         and receipt["device_type"] in ("cpu","cuda") and receipt["native_development_or_test_opened"] is False
         and receipt["matched_initialization_verified"] is True and set(receipt["fit_and_tuning_artifacts"]) == TRAIN,
         "verified-training-only-selection-seal")
    for role in TRAIN:
        role_pin = receipt["fit_and_tuning_artifacts"][role]
        need(all(pin(i) for i in role_pin.values()) and role_pin["source_safe_sha256"] == source_pin
             and role_pin["blind_input_sha256"] == source["roles"][role]["blind_sha256"]
             and role_pin["owner_label_receipt_sha256"] == source["support_pins"][role]["support_receipt_sha256"],
             "fit-and-tune-selection-provenance")
    coordinates = [(a,s,r,t) for a in FITTED for s in schedule.seeds for r in schedule.rates for t in schedule.ages]
    actual = receipt["tuning_grid"]
    need(len(actual) == len(coordinates), "full-tuning-roster")
    grid = {}
    for row, (a,s,r,t) in zip(actual, coordinates, strict=True):
        identity = {"arm": a, "seed": s, "rate": r, "age": t}
        need(set(row) == METRIC_KEYS | set(identity) and all(row[k] == v for k,v in identity.items())
             and metrics_valid(row), "full-valid-tuning-grid")
        grid[a,s,r,t] = row
    chosen = {a: choose(grid,a,schedule) for a in ("true","query_blind")}
    chosen["permuted"] = chosen["true"]
    need(receipt["choices"] == {a:{"rate":c[0],"age":c[1]} for a,c in chosen.items()},
         "selection-replay-exact-joint-choice")
    h = receipt["hybrid_grid"]
    need(len(h) == len(WEIGHTS), "hybrid-full-grid")
    for row, weight in zip(h, WEIGHTS, strict=True):
        need(set(row) == METRIC_KEYS | {"dense_weight"} and row["dense_weight"] == weight and metrics_valid(row),
             "hybrid-grid-scope")
    alpha = min(h, key=lambda r: (-r["map"], -r["complete5"], r["positive_nll"],
                                  abs(r["dense_weight"]-.50), r["dense_weight"]))["dense_weight"]
    need(receipt["hybrid_dense_weight"] == alpha and 0 < alpha < 1, "hybrid-selection-replay")
    for key in ("null_position_bin_counts", "matched_training_exposure"):
        need([r["seed"] for r in receipt[key]] == list(schedule.seeds), "matched-seed-audit-order")
    for datum in receipt["null_position_bin_counts"]:
        need(0 <= datum["forced_bin_positive_positions"] <= datum["exact_overlap_positions"] <= datum["positive_positions"]
             and 0 <= datum["unchanged_query_support_sets"] <= source["roles"]["fit"]["questions"]
             and pin(datum["assignment_sha256"]), "matched-null-audit-counter")
    for count in receipt["matched_training_exposure"]:
        tape = update_tape(source["roles"]["fit"]["questions"], schedule, count["seed"])
        expected_pin = digest(encode([batch.tolist() for batch in tape]))
        need(count["updates"] == schedule.ages[-1] and count["queries_exposed"] == sum(map(len,tape))
             and count["ordered_tape_sha256"] == expected_pin, "matched-exposure-audit-counter")
    if check_roster:
        need([(r["arm"],r["seed"]) for r in receipt["checkpoints"]] ==
             [(a,s) for a in FITTED for s in schedule.seeds] and all(
                 set(r) == {"arm","seed","filename","sha256"}
                 and r["filename"] == state_name(r["arm"],r["seed"]) and pin(r["sha256"])
                 for r in receipt["checkpoints"]), "matched-sealed-state-roster")


def reopen_selection(path, wanted, stage, source, source_pin, schedule=SCHEDULE):
    ensure_dir(path, {"selection.safe.json", "checkpoints"})
    receipt = safe(path / "selection.safe.json", wanted)
    validate_selection(receipt, source, source_pin, stage, schedule)
    model_dir = path / "checkpoints"
    ensure_dir(model_dir, {state_name(a,s) for a in FITTED for s in schedule.seeds})
    out = {}
    for r in receipt["checkpoints"]:
        arm, seed = r["arm"], r["seed"]
        name = state_name(arm, seed)
        need(set(r) == {"arm","seed","filename","sha256"} and r["filename"] == name, "state-path-cas")
        expected = model_arrays(arm, seed, schedule)
        with np.load(BytesIO(read_bytes(model_dir/name,r["sha256"],2*1024**2)),allow_pickle=False) as data:
            need(set(data.files) == set(expected), "checkpoint-array-roster")
            state = {k:data[k] for k in data.files}
        need(all(v.dtype==expected[k].dtype and v.shape==expected[k].shape and np.isfinite(v).all()
                 for k,v in state.items()), "checkpoint-frozen-shape-or-values")
        out[arm,seed] = state
    return receipt,out


def verify_rank_inventories(scores, corpus, schedule=SCHEDULE):
    roster = arms(schedule)
    candidate = [i for i,r in enumerate(roster) if r["arm"]=="query_blind"]
    equal_queries=0
    for i in range(0, corpus.scope.questions, 2):
        a,b,c=corpus.offsets[i:i+3]
        need(np.array_equal(corpus.kref[a:b],corpus.kref[b:c]),"full-identical-inventory-order")
        need(np.array_equal(scores[candidate,a:b].view(np.uint64),scores[candidate,b:c].view(np.uint64)),
             "query-blind-exact-full-logit-repeat")
        equal_queries += int(corpus.qref[i]==corpus.qref[i+1])
    return equal_queries


def save_rank(path, scores, ranks, corpus, stage, selection, source_pin, device, wall, schedule=SCHEDULE):
    equal_queries = verify_rank_inventories(scores, corpus, schedule)
    fresh_owner(path)
    ranking_pin=write_new(path/"ranking.private.npz",numeric_archive(
        {"scores":scores,"ranked_ordinals":ranks,"candidate_indptr":corpus.offsets}))
    receipt={"study":RANK_STUDY,"protocol_sha256":PROTOCOL,"stage_sha256":stage,"selection_sha256":selection,
             "e437_handoff_sha256":source_pin,"role":corpus.scope.role,"rows":corpus.scope.questions,
             "candidates":len(corpus.kref),"ranking_sha256":ranking_pin,"blind_artifacts":corpus.pins,
             "arms":arms(schedule),"native_gold_opened":False,"query_blind_bit_exact":True,
             "same_query_token_twin_count":equal_queries,"device_type":device,"rank_application_s":wall}
    return write_new(path/"rank.safe.json",encode(receipt))


def flags(p, group, labels):
    prefix="--"+group+"-"
    for name in ("tokens","features","lexical") + (("labels",) if labels else ()):
        p.add_argument(prefix+name,type=Path,required=True)
    for name in ("token-sha256","encoding-sha256","lexical-sha256"):
        p.add_argument(prefix+name,required=True)


def options(args, group, labels):
    fields=("tokens","features","lexical","token_sha256","encoding_sha256","lexical_sha256")
    return {k:getattr(args,group+"_"+k) for k in (*fields,*(("labels",) if labels else ()))}


def main():
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    f,r=sub.add_parser("fit"),sub.add_parser("rank")
    for s in (f,r):
        s.add_argument("--handoff",type=Path,required=True)
        for field in ("handoff-sha256","stage-sha256"):
            s.add_argument("--"+field,required=True)
        s.add_argument("--output",type=Path,required=True)
        s.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    for prefix in ("fit","tuning"):
        flags(f,prefix,True)
    flags(r,"target",False)
    r.add_argument("--role",choices=sorted(HELD),required=True)
    r.add_argument("--selection",type=Path,required=True)
    r.add_argument("--selection-sha256",required=True)
    args=p.parse_args()
    try:
        verify_stage(args.stage_sha256)
        source=handoff(args.handoff,args.handoff_sha256)
        dev=args.device
        if dev=="cuda":
            need(torch.cuda.is_available() and torch.cuda.device_count()==1,"one-visible-cuda-device")
        begin=perf_counter()
        if args.mode=="fit":
            (fit,_),(tune,lex)= [read_numeric(role,options(args,role,True),source,args.handoff_sha256)
                                 for role in ("fit","tuning")]
            outcome=fit_models(fit,tune,lex,dev)
            pin_=save_selection(args.output,args.handoff_sha256,args.stage_sha256,outcome,
                                {"fit":fit.pins,"tuning":tune.pins},dev,perf_counter()-begin)
        else:
            selected,weights=reopen_selection(args.selection,args.selection_sha256,args.stage_sha256,source,
                                              args.handoff_sha256)
            need(selected["device_type"]==dev,"fit-rank-device-type-mismatch")
            panel,lex=read_numeric(args.role,options(args,"target",False),source,args.handoff_sha256)
            scores,ranks=score(panel,lex,selected,weights,dev)
            pin_=save_rank(args.output,scores,ranks,panel,args.stage_sha256,args.selection_sha256,
                           args.handoff_sha256,dev,perf_counter()-begin)
        print(pin_)
    except (Stop, ValueError, KeyError, TypeError, OverflowError, OSError, RuntimeError):
        raise SystemExit("e441-role-fit-rank-or-custody") from None


if __name__=="__main__":
    main()
