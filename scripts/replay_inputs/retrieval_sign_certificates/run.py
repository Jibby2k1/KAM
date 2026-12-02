"""Freeze, solve, or independently reverify E418 finite ranking-sign certificates."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from certificates import (METHOD, SCALES, SUPPORT, TIME_LIMIT, TOL, dots, hand_fixture,
                         propose, require, transport, verify_certificate)

HERE=Path(__file__).resolve().parent
STUDY="kam-e418-ranking-sign-cone-certificates-v1"
FULL=("a3033e477e2c63164cd2b8a4b521769565e09c1a1fcfb7eff42bfcabf5bcc644",
      "0f3b88c9180c2ce22cdc0617bd4b499488ab279231c2ad9b19b8e436fa965a87",
      "2f2ca1f159615efb9881f090bca06a34c71878fe4c4988e7f19ba10f51d1056a")
TOY=("40f34d00a7f901317649650813cd350dcbcbfb427834cdac29db56f6d8dfc4ff",
     "e11fd4d4ae9f2fb3320844e9766e868bdafec9b14bb52c5bdf87fe4fbfd0495b",
     "bf36db8e8cb7d023ef810d56846a5ee769b5dc22c28c7e41ca2a2fdc0ceba0f6")
PARENT_DESIGN="a98fc6fb183c890319a28b07a3150ad566d5c80b1144f51e10ae85c0211a8ea8"
COMPARISONS=(("covered","cross"),("covered","within"),("blocked","within"))
CLASS=("forced","reversible","unresolved")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    return digest_bytes(path.read_bytes())


def verify(path,pin):
    require(path.is_file() and not path.is_symlink() and digest(path)==pin,"frozen input SHA mismatch")


def emit(path,data):
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"w") as stream:
        json.dump(data,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def boot(parent,toy,with_fitted):
    p=parent.resolve()
    f=p/"design.py"
    verify(f,PARENT_DESIGN)
    spec=importlib.util.spec_from_file_location("parent_e416_exact_design",f)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    root=p/("toy-v1" if toy else "cpu-full-v1")
    pins=TOY if toy else FULL
    verify(root/"aggregate.safe.json",pins[0])
    verify(root/"fit-release.json",pins[1])
    if with_fitted:
        verify(root/"frozen-fit-only-states.npz",pins[2])
    aggregate=json.loads((root/"aggregate.safe.json").read_text())
    fit=json.loads((root/"fit-release.json").read_text())
    require(aggregate["fit_release_sha256"]==pins[1] and fit["all_fit_states_sha256"]==pins[2]
            and fit["held_queries_scored_or_materialized"] is False
            and aggregate["source_pins"]["design.py"]==PARENT_DESIGN,"E416 data lineage status changed")
    return module,root,fit,{"E416_aggregate_sha256":pins[0],"E416_fit_release_sha256":pins[1],
                            "E416_model_state_sha256":pins[2],"E416_design_sha256":PARENT_DESIGN}


def select_indices(cases,groups,seed,role,k):
    require(len(cases)==len(groups),"misaligned candidate metadata")
    q=sorted((int(i) for i in np.unique(groups)),
             key=lambda i:(digest_bytes(f"kam-e418-query-v1/{seed}/{role}/{i}".encode("ascii")),i))
    require(len(q)>=k>0,"frozen role query count")
    return [min((int(j) for j in np.flatnonzero(groups==i)),
                key=lambda j:(digest_bytes(f"kam-e418-pair-v1/{seed}/{role}/{i}/{j}".encode("ascii")),j))
            for i in q[:k]]


def oriented(panel,gauge):
    return np.ascontiguousarray(panel.feature_matrix()*np.sign(panel.targets(gauge))[:,None],dtype="<i8")


def reconstruct(design,record,toy,pins):
    seeds=(603019,) if toy else design.SEEDS
    spec=design.TOY if toy else design.FULL
    counts={"cross":6 if toy else 12,"within":2 if toy else 4}
    bundles={}
    body={"study":STUDY,"scope":"toy" if toy else "full","seeds":list(seeds),"parent":pins,
          "protocol_sha256":digest(HERE/"PROTOCOL.md"),
          "source_sha256":{n:digest(HERE/n) for n in ("run.py","certificates.py")},
          "pre_fitting_or_LP_labels_not_used_in_row_selection":True,"prior_fitted_weights_opened_before_freeze":False,
          "per_seed_cases":{},"solver_protocol":{"method":METHOD,"per_LP_wall_timeout_seconds":TIME_LIMIT,
              "feasibility_tolerance":TOL,"candidate_denominator_order":list(SCALES),
              "cone_positive_support_cutoffs":list(SUPPORT),"one_solver_thread":True}}
    for seed in seeds:
        codes=design.codebook(seed,spec)
        held={}
        selected={}
        # The source picker receives combinatorial role indices only; no labels exist yet.
        for role in counts:
            c=design.cases(spec,role)
            g=c[:,0]*spec.vertices+c[:,1]
            selected[role]=select_indices(c,g,seed,role,counts[role])
            require(len({int(g[j]) for j in selected[role]})==counts[role],"sample repeats a query group")
            held[role]=design.panel(codes,role)
        train={r:design.panel(codes,r) for r in design.REGIMES}
        inherited=record["fit_conditions"][str(seed)]["source"]
        require(inherited["raw_query_codebook_sha256"]==design.pin(codes.query)
                and inherited["raw_key_codebook_sha256"]==design.pin(codes.key)
                and inherited["raw_canonical_factor_sha256"]==[design.pin(f) for f in codes.factors]
                and all(inherited["dev_feature_layout_sha256"][r]==design.pin(v.feature_matrix())
                        and inherited["dev_label_sign_sha256"][f"{r}/canonical"]==design.pin(np.sign(v.raw_delta))
                        for r,v in train.items()),"exact generated E416 design did not reproduce")
        X={r:oriented(p,"canonical") for r,p in train.items()}
        H={r:oriented(p,"canonical") for r,p in held.items()}
        h=np.r_[np.ones(spec.half,dtype=np.int64),-np.ones(spec.half,dtype=np.int64)]
        multipliers=np.outer(h,h).reshape(-1)
        teacher=(codes.factors[0]@codes.factors[1].T).ravel()
        require(all(np.array_equal(X[r]@teacher,np.abs(train[r].raw_delta))
                    and np.array_equal(X[r]*multipliers,oriented(train[r],"half_flip")) for r in X)
                and all(np.array_equal(H[r]@teacher,np.abs(held[r].raw_delta))
                    and np.array_equal(H[r]*multipliers,oriented(held[r],"half_flip")) for r in H),
                "exact feasible teacher or alternate signed column transport failed")
        require(np.all(np.abs(train["blocked"].raw_delta)>0)
                and np.array_equal(X["blocked"]@teacher,X["blocked"]@(multipliers*teacher))
                and np.array_equal(H["cross"]@(multipliers*teacher),-np.abs(held["cross"].raw_delta)),
                "blocked all-cross exact reversal proof failed")
        body["per_seed_cases"][str(seed)]={"oriented_train_sha256":{r:design.pin(x) for r,x in X.items()},
          "sample":{role:{"selected_base_pair_ordinals":selected[role],
                         "selected_query_group_ids":[int(held[role].group[j]) for j in selected[role]],
                         "raw_design_sha256":design.pin(held[role].feature_matrix()[selected[role]]),
                         "oriented_design_sha256":design.pin(H[role][selected[role]])} for role in counts},
          "exact_blocked_cross_gauge_reversed_pairs":len(H["cross"]),
          "feasible_true_teacher_min_integer_train_margins":{r:int((x@teacher).min()) for r,x in X.items()},
          "alternate_column_action_sha256":design.pin(multipliers)}
        bundles[seed]=(X,H,held,selected,multipliers)
    return body,bundles


def evaluate_readout(states,seed,fit,deck,h,row,signs,design):
    concrete=deck.feature_matrix()[row].astype(np.float64)/design.FEATURE_SCALE**2
    record={}
    for gauge in design.GAUGES:
        w=states[f"{seed}/{fit}/{gauge}/factorized"]
        float_score=float(concrete@w)
        signed=float_score*int(np.sign(deck.targets(gauge)[row]))
        record[gauge]={"signed_native_margin":signed,
                       "strict_pair_correct":bool(signed>design.STRICT_THRESHOLD)}
    return record


def report(body,records,fixture,elapsed=None):
    by_role={}
    for fit,role in COMPARISONS:
        name=f"{fit}_{role}"
        subset=[v for v in records if v["regime"]==fit and v["held_role"]==role]
        counts=Counter(v["certificate"]["classification"] for v in subset)
        by_seed={str(seed):{k:sum(v["source_seed"]==seed and v["certificate"]["classification"]==k for v in subset)
                           for k in CLASS} for seed in body["seeds"]}
        comparator={}
        for class_ in (*CLASS,"all"):
            chosen=[v for v in subset if class_=="all" or v["certificate"]["classification"]==class_]
            n=2*len(chosen)
            good=sum(rec["strict_pair_correct"] for v in chosen for rec in v["frozen_E416_factorized"].values())
            comparator[class_]={"correct_both_order_trials":good,"known_gauge_trials":n,
                                 "proper_scope":"fixed sample, both gauged readouts per exact held comparison"}
        by_role[name]={"certified_pairs":{k:counts[k] for k in CLASS},"pairs":len(subset),
                       "per_seed_certificate_counts":by_seed,"readout_descriptive":comparator,
                       "proposal_statuses":{"reversal":dict(Counter(str(x["lp_proposal"]["reversal"]["status"]) for x in subset)),
                                            "cone":dict(Counter(str(x["lp_proposal"]["cone"]["status"]) for x in subset
                                                                if x["lp_proposal"]["cone"] is not None))}}
    ignored=sum(v["exact_blocked_cross_gauge_reversed_pairs"] for v in body["per_seed_cases"].values())
    out={"study":STUDY,"scope":body["scope"],"status":"all_counted_claims_independently_exact",
         "sampled_results":by_role,"exact_blocked_cross_all_pair_nonidentifiability":{
            "reversible":ignored,"forced":0,"unresolved":0,"LP_used":False,
            "exact_original_and_flipped_rank_three_train_fit":True},
         "all_reported_certificates_rechecked_under_alternate_column_gauge":True,
         "fixture":fixture,"no_extrapolation_beyond_fixed_sample":True}
    if elapsed is not None:
        out["application_wall_s"]=elapsed
    return out


def solve(args,design,root,body,bundles):
    from scipy import __version__ as scipy_version
    from sympy import __version__ as sympy_version

    start=monotonic()
    fixture=hand_fixture(True)
    args.output.mkdir(mode=0o700)
    records=[]
    with np.load(root/"frozen-fit-only-states.npz",allow_pickle=False) as states:
        for seed,(X,H,decks,selected,sign) in bundles.items():
            for fit,role in COMPARISONS:
                for i in selected[role]:
                    y=H[role][i]
                    before=monotonic()
                    certificate,status=propose(X[fit],y)
                    verify_certificate(X[fit],y,certificate)
                    verify_certificate(X[fit]*sign,y*sign,transport(certificate,sign))
                    records.append({"source_seed":seed,"regime":fit,"held_role":role,"base_pair_ordinal":i,
                                    "certificate":certificate,"lp_proposal":status,
                                    "exact_both_gauges_verified":True,
                                    "case_wall_s":monotonic()-before,
                                    "frozen_E416_factorized":evaluate_readout(states,seed,fit,decks[role],y,i,sign,design)})
    evidence={"study":STUDY,"scope":body["scope"],"sample_manifest_sha256":args.sample_pin,
              "numeric_candidate_backend":{"scipy":scipy_version,"sympy":sympy_version},
              "certificates_in_exact_sample_order":records}
    p=args.output/"certificates.json"
    emit(p,evidence)
    result=report(body,records,fixture,monotonic()-start)
    result["sample_manifest_sha256"]=args.sample_pin
    result["exact_certificates_sha256"]=digest(p)
    emit(args.output/"aggregate.safe.json",result)


def replay(args,design,root,body,bundles):
    verify(args.evidence,args.evidence_pin)
    raw=json.loads(args.evidence.read_text())
    require(raw["study"]==STUDY and raw["scope"]==body["scope"]
            and raw["sample_manifest_sha256"]==args.sample_pin,"wrong evidence protocol")
    records=raw["certificates_in_exact_sample_order"]
    expected=[(s,fit,role,i) for s,b in bundles.items() for fit,role in COMPARISONS for i in b[3][role]]
    with np.load(root/"frozen-fit-only-states.npz",allow_pickle=False) as states:
        for rec,(seed,fit,role,i) in zip(records,expected,strict=True):
            require((rec["source_seed"],rec["regime"],rec["held_role"],rec["base_pair_ordinal"])==(seed,fit,role,i),
                    "duplicate, missing or unexpected witness row")
            X,H,decks,_,sign=bundles[seed]
            y=H[role][i]
            cert=rec["certificate"]
            verify_certificate(X[fit],y,cert)
            verify_certificate(X[fit]*sign,y*sign,transport(cert,sign))
            require(rec["frozen_E416_factorized"]==evaluate_readout(states,seed,fit,decks[role],y,i,sign,design),
                    "descriptive prior fitted-reader replay changed")
    out=report(body,records,hand_fixture())
    out.update({"sample_manifest_sha256":args.sample_pin,"certificates_sha256":args.evidence_pin,
                "solver_called_in_independent_replay":False})
    emit(args.output,out)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","solve","replay","fixture"))
    cli.add_argument("--toy",action="store_true")
    cli.add_argument("--parent",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    for stem in ("sample","evidence"):
        cli.add_argument(f"--{stem}",type=Path)
        cli.add_argument(f"--{stem}-pin")
    a=cli.parse_args()
    if a.mode=="fixture":
        emit(a.output,hand_fixture(True))
        return
    d,root,f,pins=boot(a.parent,a.toy,a.mode!="freeze")
    protocol,bundles=reconstruct(d,f,a.toy,pins)
    if a.mode=="freeze":
        emit(a.output,protocol)
        return
    verify(a.sample,a.sample_pin)
    require(json.loads(a.sample.read_text())==protocol,"pre-frozen sample regenerated different rows/commitments")
    if a.mode=="solve":
        solve(a,d,root,protocol,bundles)
    else:
        replay(a,d,root,protocol,bundles)


if __name__=="__main__":
    main()
