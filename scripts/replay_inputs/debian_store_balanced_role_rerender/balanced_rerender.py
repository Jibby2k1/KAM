#!/usr/bin/env python3
"""Paired cue swaps with unchanged visible Sid store and equal cross-fit role occurrence."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import importlib.util
import json
import os
from pathlib import Path


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
DIAG=BASE/"debian_store_membership_diagnostic"
ORIGINAL=BASE/"debian_store_local_address_scout"
PRIVATE=ROOT/"restricted"
LOCK=ROOT/"run-lock.json"
DEPTHS=(1,4,16,64)
GENERIC=("software","package")
PINS={
    "membership_aggregate":"9e784093be25f52a22ddce18018edd0145873c7f73bf60eb40f55e352fdd29f1",
    "original_writer_projection_prep":"44b00684f7f3f2d886c58e8d3d84d97b1078c2196812473e553cde34e41fba7a",
    "probe_source":"bbfb90bc0556933042fec005e1b52b76b7f9a14498ef0363168f7dda7d651262",
    "discovery_source_lock":"60f0bc5ac9256fc1fdf056e528d108520d2d5a3c1f6e2478e6868c04c845f5fd",
    "later_source_lock":"01cb01bca7539a746f42b5ab502e53ccade0060f019e4bfc652063c376756234",
}
SOURCE_HOME={
    "discovery":("debian_translation_en_feasibility","run-lock.json","discovery_source_lock",(0,1)),
    "late_role_purged":("debian_metadata_last_pair_identical_merge","source-lock.json","later_source_lock",(3,4)),
}


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    diagn=load("scope_rarity",DIAG/"diagnose_store.py")
    store,dense,lex,roster=diagn.api()
    assert lex.digest(DIAG/"aggregate-receipt.json")==PINS["membership_aggregate"]
    assert lex.digest(ORIGINAL/"preparation-receipt.json")==PINS["original_writer_projection_prep"]
    source_path=BASE/"debian_translation_en_feasibility/probe.py"
    assert lex.digest(source_path)==PINS["probe_source"]
    return store,lex,roster,source_path


def token(lex,*items):
    return sha256(lex.packed(items)).hexdigest()


def fixture(store,lex):
    pool=["a","b","c"]
    rank=sorted(pool,key=lambda x:token(lex,"generated-balanced",pool,x))
    assert rank==sorted(pool,key=lambda x:token(lex,"generated-balanced",pool,x))
    labels=("a","b")
    no_query_hits=[rank[0]==gold for gold in labels]
    assert sum(no_query_hits)<=1 and not all(no_query_hits)
    candidate={"a":[["red","example","choice"]],"b":[["blue","other","choice"]],"c":[["gray","idle","fixture"]]}
    index=store.local_index(lex)(candidate)
    assert index.retrieve(["red","example"])["bm25_trigram_rrf"][0]=="a"
    assert index.retrieve(["blue","other"])["bm25_trigram_rrf"][0]=="b"


def freeze(lex):
    assert not PRIVATE.exists() and not LOCK.exists()
    lex.write_new(LOCK,{
        "protocol":"kam-ld06-debian-role-balanced-store-rerender-v1","code_sha256":lex.digest(Path(__file__)),"prior_pins":PINS,
        "scope":"The same sealed development episodes and two existing source capture pairs. Report each block separately; no learned model, natural evaluation, unknowns or final cohort.",
        "counterfactual_primary":"One role-A and one role-B query per eligible common store and cutoff. Source-role targets are the original registered target and in-scope sham package. Source qualification applies the original signed body selector independently to both; retain distinct normalized authored cues with exact source associations. Each role is positive once and absent as an indicator from ranking. Same complete candidate roles, scope, order and source profiles for both queries at each cutoff.",
        "crossfit":"Split original blind full memberships into two folds by SHA256 of sorted opaque candidate identities without cue, date or labels. Fit per-cutoff appearance counts on opposite fold unlabeled original memberships only. Retain opposing roles only if their cross-fit counts are equal at both cutoffs. Same counts and neutral ranks for both role views.",
        "data_only_selection":"Point-in-time normalized Package/Source/Section/unversioned Provides profiles are reused byte-for-byte. The source curator must verify both actual changed roles and stable control values against signed data, then remove values/actions before emitting rank inputs. Source presence does not imply semantic uniqueness.",
        "stable_control_quota":"Within each retained block choose floor(N/4) stores via hash ordering independent of role, then one qualifying independently authored stable Sid visible key by hash-ordered eligible addresses. Reach at least ceil(N/5) controls; unchanged source Version and common writer value must agree at both dates, and exact typed control must pass. Control body must differ from both opposing role cues.",
        "minimum_source_gate":"At least 20 opposing pairs in each block and stable quota met. Otherwise record source coverage and stop before rank stage. Fixture verifies exact balanced no-cue impossibility and authored cue flip without using natural outcomes.",
        "deterministic_order":"Within a common store and cutoff use fixed permutation hash of sorted candidate identities and candidate ID, independent of role, query, labels and outcome. Lexical output ranking keeps existing stable opaque-ID ties. Commit full presentation order before ranking.",
        "methods":["neutral_permutation_first","crossfit_rarity","generic_synopsis","generic_metadata","authored_synopsis","authored_metadata"],
        "depths":list(DEPTHS),
        "evaluation":"Report individual both-date association and simultaneous opposing-role recovery across both dates. Also report stable direct typed parity and ranked association. No-cue arms must reproduce literal rank arrays between role views and have zero joint opposing successes at one. Any hit at depth>1 may recover both alternatives by keeping multiple candidates. Treat ranking claims as association-only.",
    })


def check(lex):
    lock=lex.read(LOCK)
    assert lock["code_sha256"]==lex.digest(Path(__file__)) and lock["prior_pins"]==PINS
    return lock


def writer_context(store,lex,roster,cases):
    _,dev,pin=store.validated_input(lex,roster)
    stream_hash=sha256()
    seen={}
    with gzip.open(dev,"rb") as f:
        for raw in f:
            stream_hash.update(raw)
            row=json.loads(raw)
            if row["case_id"] not in cases:
                continue
            assert row["case_id"] not in seen
            visible={tuple(key):val for field in ("common_prefill","common_suffix") for key,val in row[field]
                     if tuple(key[1:])==store.SCOPE}
            a=tuple(row["common_query"])
            d=tuple(row["view_intervention"]["sham"][1])
            assert a[1:]==d[1:]==store.SCOPE and a in visible and d in visible and d!=a
            assert row["view_intervention"]["current"][0]==row["view_intervention"]["sham"][0]=="put"
            newer=(row["view_intervention"]["current"][2],row["view_intervention"]["sham"][2])
            seen[row["case_id"]]=(a[0],d[0],{key[0]:value for key,value in visible.items()},newer)
    assert stream_hash.hexdigest()==pin["canonical_jsonl_sha256"] and set(seen)==set(cases)
    return seen


def fold_counts(lex,inputs):
    data,folds=defaultdict(Counter),{}
    for tag,(cut,ids) in inputs["stores"].items():
        assert ids==sorted(set(ids))
        code=int(token(lex,"blind-cutoff-matched-pool-fold-v1",ids)[0],16)%2
        folds[tag]=code
        data[cut,code].update(ids)
    assert all(data[cut,0] and data[cut,1] for cut,_ in data)
    return data,folds


def signed_qualify(lex,roster,source_path,block,phase_cases,writer):
    folder,file,pin,cuts=SOURCE_HOME[block]
    archive=BASE/folder
    source=load("sealed_signed_alt",source_path)
    assert lex.digest(archive/file)==PINS[pin]
    assets=lex.read(archive/file)["assets"]
    acquired=lex.read(archive/"acquisition-receipt.json")
    assert acquired["verified"] and len(acquired["attempts"])==2
    assert all(item["hash_and_length_verified"] for item in acquired["attempts"])
    source.ROOT=archive
    raw_targets={name.encode("ascii") for case in phase_cases for name in writer[case][2]}
    catalogs, references, registers, translations=[],[],set(),[]
    for asset in assets:
        catalog,refs,cues=source.signed_binary(asset,raw_targets,roster)
        catalogs.append(catalog)
        references.append(refs)
        registers.update(cues)
        translations.append(source.read_translations(asset,raw_targets)[0])
    both=set(catalogs[0]).intersection(catalogs[1])
    # The original gate compares the registered before/after versions to the signed binary catalogue.
    # Stable controls retain their equal pair; genuine changed roles are checked against writer records below.
    fake={name:(name,catalogs[0][name][0],catalogs[1][name][0],"observed",0,1) for name in both}
    eligible,_=roster.synopsis_gate({"development":fake},{0:catalogs[0],1:catalogs[1]},{"development":1})
    normalized, counts={},Counter()
    for package in eligible["development"]:
        if package not in references[0] or package not in references[1] or references[0][package]!=references[1][package]:
            continue
        key=(package,references[0][package])
        two=[view.get(key,()) for view in translations]
        if any(len(row)!=1 for row in two):
            continue
        left,right=[next(iter(one)) for one in two]
        assert package in catalogs[0] and package in catalogs[1]
        a,b=catalogs[0][package],catalogs[1][package]
        if left!=right or roster.lexical_tokens(left[0])!=roster.lexical_tokens(a[3]):
            continue
        original=roster.lexical_tokens(a[3])
        body=source.choose(left[1],roster,original,{package,a[1],b[1]},{a[0],b[0],a[2],b[2]},registers,counts)
        if body:
            normalized[package.decode("ascii")]=body
    return normalized,catalogs,{"candidate_packages_read_only":len(raw_targets),"authored_body_qualified_names":len(normalized)}


def prepare(store,lex,roster,source_path):
    check(lex)
    raw=store.registered_projection(lex,"rank-inputs.json.gz")
    labels=store.registered_projection(lex,"labels.json.gz")
    source_typed=store.registered_projection(lex,"typed-inputs.json.gz")
    writer=writer_context(store,lex,roster,labels)
    freq,folds=fold_counts(lex,raw)
    new_queries,typed_queries,ground,visible={},{},{},{}
    reference_counts={}
    for block in SOURCE_HOME:
        phase={case:row for case,row in labels.items() if row["block"]==block}
        authored,catalogs,reference=signed_qualify(lex,roster,source_path,block,phase,writer)
        filters=Counter()
        qualified={}
        for case,row in phase.items():
            subject,sham,records,newer=writer[case]
            if any(name not in authored for name in (subject,sham)):
                continue
            filters["both_roles_source_qualified"]+=1
            if tuple(authored[subject])==tuple(authored[sham]):
                filters["same_normalized_opposing_cue"]+=1
                continue
            for i,name in enumerate((subject,sham)):
                left,right=[table[name.encode("ascii")][0].decode("ascii") for table in catalogs]
                assert left==records[name] and right==newer[i] and left!=right
            views=[]
            for item in row["pair"]:
                old_scope,old_words=raw["requests"][item["body"]]
                assert tuple(old_words)==tuple(authored[subject])
                cut,ids=raw["stores"][old_scope]
                registry=source_typed[item["typed"]]["registry"]
                assert sorted(registry.values())==ids
                a,b=[registry[name] for name in (subject,sham)]
                assert a==item["target"] and a!=b
                fold=folds[old_scope]
                counts=freq[cut,1-fold]
                if counts[a]!=counts[b]:
                    break
                views.append((old_scope,cut,fold,ids,registry))
            if len(views)<2:
                filters["roles_with_distinct_crossfit_counts"]+=1
                continue
            filters["retained_balanced_opposing_cue_pairs"]+=1
            stable=[]
            for name in set(records).intersection(authored)-{subject,sham}:
                key=name.encode("ascii")
                if key in catalogs[0] and key in catalogs[1]:
                    old=catalogs[0][key][0].decode("ascii")
                    new=catalogs[1][key][0].decode("ascii")
                    if old==new==records[name] and tuple(authored[name]) not in {tuple(authored[subject]),tuple(authored[sham])}:
                        stable.append(name)
            stable.sort(key=lambda name:token(lex,"stable-unchanged-identity-v1",sorted(view[0] for view in views),name))
            qualified[case]=(subject,sham,views,stable)
        ordered=sorted(qualified,key=lambda case:token(lex,"stable-quota-order-v1",*[view[0] for view in qualified[case][2]]))
        stable_selected={case:qualified[case][3][0] for case in [case for case in ordered if qualified[case][3]][:len(ordered)//4]}
        reference_counts[block]={"initial_cases":len(phase),"source_catalogue_qualification":reference,
                    "source_filters":dict(filters),"balanced_opposing_pairs":len(ordered),
                    "stable_direct_controls":len(stable_selected),"stable_control_candidates_for_case_count":sum(bool(value[3]) for value in qualified.values()),
                    "minimum_support_pass":len(ordered)>=20 and 5*len(stable_selected)>=len(ordered)}
        for case in ordered:
            subject,sham,views,_=qualified[case]
            role_names={"first":subject,"opposing":sham}
            if case in stable_selected:
                role_names["unchanged"]=stable_selected[case]
            packed={"block":block,"roles":{role:[] for role in role_names}}
            for old_scope,cut,fold,ids,registry in views:
                order=sorted(ids,key=lambda cid:token(lex,"common-role-independent-row-order-v1",ids,cid))
                assert sorted(order)==ids
                observed={"cutoff":cut,"fold":fold,"permuted_candidates":order,
                          "crossfit_counts":{cid:freq[cut,1-fold][cid] for cid in order}}
                assert visible.setdefault(old_scope,observed)==observed
                assert observed["crossfit_counts"][registry[subject]]==observed["crossfit_counts"][registry[sham]]
                for role,name in role_names.items():
                    qid=token(lex,"balanced-role-blinded-query-v1",old_scope,authored[name])
                    tid=token(lex,"separate-exact-typed-branch-v1",old_scope,name)
                    assert qid not in new_queries and tid not in typed_queries
                    new_queries[qid]=[old_scope,authored[name]]
                    typed_queries[tid]={"canonical":name,"exact_membership":registry}
                    packed["roles"][role].append({"query":qid,"typed":tid,"candidate":registry[name],"scope":old_scope})
            ground[case]=packed
    supports=all(rec["minimum_support_pass"] for rec in reference_counts.values())
    lex.write_new(ROOT/"source-gate.json",{"lock_sha256":lex.digest(LOCK),"block_counts":reference_counts,
        "source_support_gate_pass":supports,"writes_attempted":0,"qualification_before_rank":True,
        "semantic_singletons_independently_adjudicated":False})
    if not supports:
        return
    PRIVATE.mkdir(mode=0o700)
    products={
       "blind-inputs.json.gz":{"queries":new_queries,"stores":visible,"profiles":raw["profiles"]},
       "typed-inputs.json.gz":typed_queries,"labels.json.gz":ground,
    }
    digests={name:lex.write_new(PRIVATE/name,data,compressed=True) for name,data in products.items()}
    lex.write_new(ROOT/"preparation-receipt.json",{"lock_sha256":lex.digest(LOCK),"source_gate_sha256":lex.digest(ROOT/"source-gate.json"),
          "projection_digests":digests,"common_store_order_frozen":True,"opposing_labels_not_visible_to_ranker":True})


def projection(lex,name):
    check(lex)
    receipt=lex.read(ROOT/"preparation-receipt.json")
    assert receipt["lock_sha256"]==lex.digest(LOCK) and receipt["source_gate_sha256"]==lex.digest(ROOT/"source-gate.json")
    assert lex.read(ROOT/"source-gate.json")["source_support_gate_pass"]
    path=PRIVATE/name
    assert lex.digest(path)==receipt["projection_digests"][name]
    return lex.read_gzip(path)


def seal(lex,role,name,data):
    digest=lex.write_new(PRIVATE/name,data,compressed=True)
    lex.write_new(ROOT/(role+"-seal.json"),{"lock_sha256":lex.digest(LOCK),"bytes_sha256":digest,
                  "preparation_sha256":lex.digest(ROOT/"preparation-receipt.json")})


def rank(store,lex):
    data=projection(lex,"blind-inputs.json.gz")
    cls=store.local_index(lex)
    common={}
    for obs,row in data["stores"].items():
        order=row["permuted_candidates"]
        profiles=data["profiles"][str(row["cutoff"])]
        indexes={arm:cls({cid:profiles[arm][cid] for cid in sorted(order)}) for arm in ("synopsis","metadata")}
        fixed={"neutral_permutation_first":order,
               "crossfit_rarity":sorted(order,key=lambda cid:(row["crossfit_counts"][cid],cid))}
        for arm,index in indexes.items():
            fixed["generic_"+arm]=index.retrieve(list(GENERIC))["bm25_trigram_rrf"]
        common[obs]=fixed,indexes
    scores={}
    for qid,(obs,words) in data["queries"].items():
        fixed,idx=common[obs]
        scores[qid]={"scope":obs,**fixed,
                     **{"authored_"+arm:index.retrieve(words)["bm25_trigram_rrf"] for arm,index in idx.items()}}
    seal(lex,"lexical","ranks.json.gz",scores)


def typed(lex):
    data=projection(lex,"typed-inputs.json.gz")
    lookup={key:row["exact_membership"].get(row["canonical"]) for key,row in data.items()}
    seal(lex,"typed","typed-results.json.gz",lookup)


def sealed(lex,role,name):
    record=lex.read(ROOT/(role+"-seal.json"))
    path=PRIVATE/name
    assert record["lock_sha256"]==lex.digest(LOCK) and record["bytes_sha256"]==lex.digest(path)
    assert record["preparation_sha256"]==lex.digest(ROOT/"preparation-receipt.json")
    return lex.read_gzip(path),record["bytes_sha256"]


def score(lex,out):
    ranks,rank_sha=sealed(lex,"lexical","ranks.json.gz")
    exact,typed_sha=sealed(lex,"typed","typed-results.json.gz")
    truth=projection(lex,"labels.json.gz")
    in_metrics={}
    for block in SOURCE_HOME:
        group=[row["roles"] for row in truth.values() if row["block"]==block]
        aux=Counter()
        metrics={name:{str(k):Counter() for k in DEPTHS} for name in check(lex)["methods"]}
        for record in group:
            a,b=record["first"],record["opposing"]
            assert [item["scope"] for item in a]==[item["scope"] for item in b]
            assert all(x["candidate"]!=y["candidate"] for x,y in zip(a,b,strict=True))
            assert all(exact[v["typed"]]==v["candidate"] for role in record.values() for v in role)
            for arm,steps in metrics.items():
                fixed=not arm.startswith("authored_")
                if fixed:
                    assert all(ranks[x["query"]][arm]==ranks[y["query"]][arm] for x,y in zip(a,b,strict=True))
                for k,report in steps.items():
                    includes=lambda views:all(v["candidate"] in ranks[v["query"]][arm][:int(k)] for v in views)
                    pos,opp=includes(a),includes(b)
                    report["first_both_dates"]+=pos
                    report["opposing_both_dates"]+=opp
                    report["both_roles_both_dates"]+=pos and opp
                    report["balanced_individual_role_hits"]+=pos+opp
                    if "unchanged" in record:
                        report["unchanged_direct_both_dates"]+=includes(record["unchanged"])
                    if fixed and k=="1":
                        assert not (pos and opp)
            aux["exact_typed_pair_parity"]+=1
            aux["exact_typed_unchanged_parity"]+="unchanged" in record
        in_metrics[block]={"opposing_pairs":len(group),"typed_controls":aux,"paired_retrieval":metrics}
    lex.write_new(out,{"protocol":check(lex)["protocol"],"lock_sha256":lex.digest(LOCK),"rank_sha256":rank_sha,"typed_sha256":typed_sha,
         "source_gate_sha256":lex.digest(ROOT/"source-gate.json"),"blocks":in_metrics,
         "scope":"CPU association-only opposing cue swap at fixed visible membership and row order, with unconditional text and membership-only controls. No independent semantic uniqueness or wrong-role meaning adjudication.",
         "dense_profiling_executed":False,"natural_evaluation_or_new_source_downloads":0})


def main():
    assert __debug__
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fixture","freeze","prepare","rank","typed","score"))
    p.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    a=p.parse_args()
    store,lex,roster,source=dependencies()
    if a.stage=="fixture":
        fixture(store,lex)
    elif a.stage=="freeze":
        freeze(lex)
    elif a.stage=="prepare":
        prepare(store,lex,roster,source)
    elif a.stage=="rank":
        rank(store,lex)
    elif a.stage=="typed":
        typed(lex)
    else:
        score(lex,a.output)


if __name__=="__main__":
    main()
