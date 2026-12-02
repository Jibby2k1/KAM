"""Authenticated fit-only selection and independent blind ContractNLI ranking."""
from argparse import ArgumentParser
from io import BytesIO
import os
from pathlib import Path
import stat
from time import perf_counter

import numpy as np
import torch

from contract_ranker_e430 import FITTED, PLAIN, SCHEDULE, fit_models, keys_from_sequences, score_suite
from e424_features import BASE_FILES, Corpus, Scope, feature_arrays, lexical_arrays
from e424_io import Stop, digest, encode, fresh_owner, lines, need, pin, read_bytes, stage_lock, stable_json, write_new
from e424_model import model_arrays

ROOT=Path(__file__).resolve().parent
MANIFEST="E430_RANKER.sha256"
PROTOCOL="a3f95b69267c009c918509b4844df0cff5b52d147de64aa4dd3d4e99fe0a47b9"
STUDY="kam-contractnli-frozen-ranker-e430-v1"
E5_REVISION="ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_TOKENIZER="d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
E5_POLICY="38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
SOURCES={
    "official-development":(48,"60e2683b6dd46d61d3e4a1727854cae539a8def16cc7c59a56e59521c4b64f30",
                            "9171d8d24c133f506c3ab265bfe03f3326df3f7d310d4a62b0109bdf418272f1"),
    "official-test":(128,"4cdb237fcb791235b08635539645517410c583a4d30dca7934370cc205b8d4de",
                     "d7e771f058de60691f1ca61394cacef64c3754e232b776954cc3962bc8da1be0"),
}
STAGE_FILES={"PROSPECTIVE_E430.md","e424_model.py","e424_io.py","e424_features.py","export_finqa_role_labels.py",
             "e426_model.py","contract_ranker_e430.py","contract_stage_e430.py","fixture_e430.py",
             "GENERATED_E430.safe.json","HANDOFF_E430.md"}
RAW_LIMIT=256 * 1024**2


def ensure_dir(path, roster=None):
    st=path.stat(follow_symlinks=False)
    need(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode)==0o700 and st.st_uid==os.geteuid()
         and path==path.resolve(), "e430-exact-owner-directory")
    if roster is not None:
        need({child.name for child in path.iterdir()}==set(roster), "e430-owner-file-roster")


def read_safe(path, reference):
    return stable_json(read_bytes(path,reference,2*1024**2,private=False))


def same_role(role, token, encode_doc, lex, scope):
    need(token["role"]==encode_doc["role"]==lex["role"]==role
         and token["encoder_revision"]==encode_doc["encoder_revision"]==E5_REVISION
         and token["tokenizer_sha256"]==E5_TOKENIZER and token["long_input_policy_sha256"]==E5_POLICY
         and token["study"]=="kam-contractnli-e430-centered-span-v1"
         and lex["target_original_span_only"] is True and lex["gold_or_model_scores_opened"] is False
         and lex["candidate_instances"]==scope.candidates and lex["questions"]==scope.questions
         and token["no_truncation"] is True and token["gold_or_model_scores_opened"] is False
         and not token["table_rows"] and 1<=token["unique_query_tokens"]<=17
         and encode_doc["native_ranked_or_any_labels_opened"] is False
         and encode_doc["dimension"]==384 and encode_doc["dtype"]=="FP32"
         and lex["tokens_sha256"]==encode_doc["input_token_sha256"]==token["tokens_sha256"]
         and lex["source_safe_sha256"]==token["source_safe_sha256"]==scope.source
         and lex["blind_input_sha256"]==token["blind_input_sha256"]==scope.wire,
         "e430-token-feature-or-lexical-bindings")
    if role in SOURCES:
        rows, source, verify_sha=SOURCES[role]
        need(scope.questions==rows and scope.source==source
             and lex["source_verifier_sha256"]==token["source_verifier_sha256"]==verify_sha,
             "e430-frozen-held-source-or-verifier")


def numeric(role,pins,schedule=SCHEDULE):
    bundle, lexical_path=pins["bundle"],pins["lexical"]
    ensure_dir(bundle,BASE_FILES)
    ensure_dir(lexical_path,{"lexical.private.npz","lexical-receipt.safe.json"})
    token = read_safe(bundle/"token-receipt.safe.json",pins["token_pin"])
    e5 = read_safe(bundle/"encoding.safe.json",pins["encoding_pin"])
    lex = read_safe(lexical_path/"lexical-receipt.safe.json",pins["lexical_pin"])
    need(lex["token_receipt_sha256"]==e5["source_receipt_sha256"]==pins["token_pin"],
         "e430-feature-or-lexical-token-receipt-pin")
    scope=Scope(role,token["source_safe_sha256"],token["blind_input_sha256"],
                token["questions"],None,candidates=token["candidate_instances"])
    need(type(scope.questions) is int and 0<scope.questions<=3530 and
         type(scope.candidates) is int and scope.questions<=scope.candidates<=3530*4096,
         "e430-shape-limits")
    same_role(role,token,e5,lex,scope)
    t_wire=read_bytes(bundle/"tokens.private.npz",token["tokens_sha256"],RAW_LIMIT)
    qref,kref,kinds,offs,q_count,k_count=lexical_arrays(t_wire,token,scope)
    with np.load(BytesIO(t_wire),allow_pickle=False) as token_arrays:
        templates=keys_from_sequences(token_arrays["query_tokens"],token_arrays["query_sequence_indptr"])
    need(len(templates)==q_count==len(set(templates)), "e430-template-token-identity")
    features = read_bytes(bundle/"features.private.npz",e5["features_sha256"],RAW_LIMIT)
    q,k=feature_arrays(features,scope.dimension,q_count,k_count)
    with np.load(BytesIO(read_bytes(lexical_path/"lexical.private.npz",lex["scores_sha256"],RAW_LIMIT)),
                 allow_pickle=False) as scores:
        need(set(scores.files)=={"scores","candidate_indptr"},"e430-lexical-array-roster")
        flat=scores["scores"]
        need(scores["candidate_indptr"].dtype==np.int64 and np.array_equal(scores["candidate_indptr"],offs),
             "e430-lexical-unchanged-inventory")
    need(flat.dtype==np.float64 and flat.shape==(int(offs[-1]),) and np.isfinite(flat).all()
         and (flat>=0).all(),"e430-bm25-score-range")
    data_pins={"token_receipt_sha256":pins["token_pin"],"encoding_receipt_sha256":pins["encoding_pin"],
               "lexical_receipt_sha256":pins["lexical_pin"],"features_sha256":e5["features_sha256"],
               "tokens_sha256":token["tokens_sha256"],"lexical_scores_sha256":lex["scores_sha256"],
               "source_safe_sha256":scope.source,"blind_input_sha256":scope.wire}
    groups,supports = load_supports(role,pins,scope,offs,token) if role in ("fit","tuning") else (None,None)
    if groups is not None:
        need(lex["source_verifier_sha256"]==token["source_verifier_sha256"],"e430-train-source-verifier")
        data_pins["owner_labels_sha256"]=pins["labels_pin"]
    return Corpus(scope,q,k,qref,kref,kinds,offs,groups,supports,data_pins),templates,flat


def load_supports(role,pins,scope,offs,token):
    labels=pins["labels"]
    receipt_file=labels/"train-source.safe.json"
    verifier=labels/"train-verifier.safe.json"
    body_file=labels/f"{role}-supports.private.jsonl"
    ensure_dir(labels,{receipt_file.name,verifier.name,body_file.name})
    info=read_safe(receipt_file,pins["labels_pin"])
    need(info["study"]=="kam-contractnli-e430-owner-train-v1"
         and info["official_train_sha256"]=="dbceb356cd6203b35b27be94a5fa85e499a81c34c42c89ad53060b39f0257ba5"
         and info["official_author_catalog_sha256"]=="3bad5c0b4f5185f54389067bc253b26ae3488baf0e82412f031d9b96619cbc0f"
         and info["total_native_entailment_queries"]==3530
         and not info["cross_role_document_edges"]
         and pins["labels_pin"]==scope.source, "e430-unchanged-training-label-scope")
    proof=read_safe(verifier,token["source_verifier_sha256"])
    need(proof["study"]=="kam-contractnli-e430-owner-train-verification-v1"
         and proof["train_source_sha256"]==scope.source
         and proof["official_train_sha256"]==info["official_train_sha256"]
         and proof["prior_training_count_verifier_sha256"]==info["prior_training_count_verifier_sha256"]
         and proof["independent_source_projection_exact"] is True,
         "e430-exact-independent-training-verifier")
    role_info=info[role]
    need(all(value==role_info[name] for name,value in proof["roles"][role].items()),
         "e430-train-role-verified-receipt")
    need(role_info["questions"]==scope.questions and role_info["reader_sha256"]==scope.wire
         and role_info["candidate_instances"]==int(offs[-1]), "e430-opaque-label-role-binding")
    support=[]
    groups=[]
    for i,row in enumerate(lines(read_bytes(body_file,role_info["owner_support_sha256"],RAW_LIMIT),scope.questions)):
        gold=row["support_ordinals"]
        need(set(row)=={"ordinal","component","support_ordinals"} and type(row["ordinal"]) is int
             and row["ordinal"]==i and pin(row["component"]) and type(gold) is list and gold
             and all(type(g) is int and 0<=g<offs[i+1]-offs[i] for g in gold)
             and gold==sorted(set(gold)), "e430-original-support-membership")
        support.append(tuple(gold))
        groups.append(row["component"])
    limit=120 if role=="fit" else 40
    need(len(set(groups))>=limit and len(set(groups))==role_info["components"],"e430-train-source-component-floor")
    return tuple(groups),tuple(support)


def pack_npz(data):
    raw=BytesIO()
    np.savez(raw,**data)
    return raw.getvalue()


def verify_stage(manifest):
    members=stage_lock(ROOT,MANIFEST,manifest,STAGE_FILES)
    need(members["PROSPECTIVE_E430.md"]==PROTOCOL,"e430-stage-protocol")


def all_record_keys(schedule):
    return [(a,s) for a in FITTED for s in schedule.seeds]


def save_selection(output, fit, tune, stage, device, schedule=SCHEDULE):
    t0=perf_counter()
    notes,states=fit_models(fit,tune,schedule,device)
    need(list(states)==all_record_keys(schedule),"e430-selection-record-order")
    fresh_owner(output)
    folder=output/"checkpoints"
    folder.mkdir(mode=0o700)
    roster=[]
    for (arm,seed), state in states.items():
        name=f"{arm}-{seed}.npz"
        roster.append({"arm":arm,"seed":seed,"filename":name,
                       "sha256":write_new(folder/name,pack_npz(state))})
    receipt={"study":STUDY,"stage_sha256":stage,"protocol_sha256":PROTOCOL,"device_type":device,
             "native_development_or_test_opened":False,"fit":fit[0].pins,"tuning":tune[0].pins,
             "checkpoints":roster,"fitting_application_s":perf_counter()-t0,**notes}
    return write_new(output/"selection.safe.json",encode(receipt))


def authenticate_selection(directory, want, stage, schedule=SCHEDULE):
    ensure_dir(directory,{"selection.safe.json","checkpoints"})
    receipt=read_safe(directory/"selection.safe.json",want)
    need(receipt["study"]==STUDY and receipt["stage_sha256"]==stage and receipt["protocol_sha256"]==PROTOCOL
         and receipt["native_development_or_test_opened"] is False
         and receipt["choices"]["true"]==receipt["choices"]["permuted"]
         and len(receipt["tuning_grid"])==len(FITTED)*len(schedule.seeds)*len(schedule.rates)*len(schedule.ages),
         "e430-authenticated-fit-selection")
    dossiers=receipt["checkpoints"]
    need([(r["arm"],r["seed"]) for r in dossiers]==all_record_keys(schedule),"e430-complete-state-records")
    states={}
    folder=directory/"checkpoints"
    ensure_dir(folder,{f"{a}-{s}.npz" for a,s in all_record_keys(schedule)})
    for rec in dossiers:
        arm,seed=rec["arm"],rec["seed"]
        name=f"{arm}-{seed}.npz"
        need(rec["filename"]==name,"e430-exact-state-path")
        with np.load(BytesIO(read_bytes(folder/name,rec["sha256"],4*1024**2)),allow_pickle=False) as arrays:
            example=model_arrays(arm,seed,schedule)
            need(set(arrays.files)==set(example),"e430-exact-state-roster")
            state={k:arrays[k] for k in arrays.files}
            need(all(v.dtype==example[k].dtype and v.shape==example[k].shape and np.isfinite(v).all()
                     for k,v in state.items()),"e430-exact-state-geometry")
        states[arm,seed]=state
    return receipt,states


def save_rank(output, target, selection, receipt, states, stage, device, schedule=SCHEDULE):
    t0=perf_counter()
    arms, scores, rank=score_suite(target,receipt,states,schedule,device)
    corpus=target[0]
    fresh_owner(output)
    arr=pack_npz({"scores":scores,"candidate_indptr":corpus.offsets,"ranked_ordinals":rank})
    return write_new(output/"rank.safe.json",encode({
        "study":STUDY,"protocol_sha256":PROTOCOL,"stage_sha256":stage,
        "role":corpus.scope.role,"rows":corpus.scope.questions,"candidates":len(corpus.kref),
        "source_safe_sha256":corpus.scope.source,"selection_sha256":selection,
        "blind_artifacts":corpus.pins,"arms":arms,"ranking_sha256":write_new(output/"ranking.private.npz",arr),
        "native_gold_opened":False,"device_type":device,"rank_application_s":perf_counter()-t0,
    }))


def flags(parser, group, labelled):
    prefix="--"+group+"-"
    for name in ("bundle","lexical"):
        parser.add_argument(prefix+name,type=Path,required=True)
    for name in ("token-pin","encoding-pin","lexical-pin"):
        parser.add_argument(prefix+name,required=True)
    if labelled:
        parser.add_argument(prefix+"labels",type=Path,required=True)
        parser.add_argument(prefix+"labels-pin",required=True)


def pack_flags(args,group,labels=False):
    names=("bundle","lexical","token_pin","encoding_pin","lexical_pin")
    if labels: names+=("labels","labels_pin")
    return {n:getattr(args,group+"_"+n) for n in names}


def main():
    parser=ArgumentParser(description=__doc__)
    command=parser.add_subparsers(dest="mode",required=True)
    fit,rank=command.add_parser("fit"),command.add_parser("rank")
    for cmd in (fit,rank):
        cmd.add_argument("--stage-sha256",required=True)
        cmd.add_argument("--output",type=Path,required=True)
        cmd.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    for role in ("fit","tuning"): flags(fit,role,True)
    flags(rank,"held",False)
    rank.add_argument("--selection-dir",type=Path,required=True)
    rank.add_argument("--selection-sha256",required=True)
    rank.add_argument("--role",choices=sorted(SOURCES),required=True)
    args=parser.parse_args()
    verify_stage(args.stage_sha256)
    if args.device=="cuda":
        need(torch.cuda.is_available() and torch.cuda.device_count()==1,"e430-exact-one-accelerator")
    if args.mode=="fit":
        prepared=[numeric(r,pack_flags(args,r,True)) for r in ("fit","tuning")]
        controls=[p[0].scope for p in prepared]
        need(controls[0].source==controls[1].source and sum(c.questions for c in controls)==3530,
             "e430-unchanged-official-training-entailment-denominator")
        print(save_selection(args.output,*prepared,args.stage_sha256,args.device))
    else:
        receipt,states=authenticate_selection(args.selection_dir,args.selection_sha256,args.stage_sha256)
        target=numeric(args.role,pack_flags(args,"held"))
        print(save_rank(args.output,target,args.selection_sha256,receipt,states,args.stage_sha256,args.device))


if __name__=="__main__":
    try:
        main()
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError,KeyError,TypeError,ValueError):
        raise SystemExit("e430-source-rank-or-custody") from None
