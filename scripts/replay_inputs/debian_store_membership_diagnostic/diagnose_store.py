#!/usr/bin/env python3
"""Fit-free comparison of scoped-store topology and sealed address baselines."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import importlib.util
import json
import os
from pathlib import Path
from statistics import median


ROOT=Path(__file__).resolve().parent
STORE=ROOT.parent/"debian_store_local_address_scout"
LOCK=ROOT/"run-lock.json"
PRIVATE=ROOT/"restricted"
DEPTHS=(1,4,16,64)
GENERIC=("software","package")
FILES={"store_scout.py":"4a0a9cd240ddaab81947cb04bbfd65d75ea6c9d7c6cff4beee58a5afdec04076",
       "run-lock.json":"d02b4d7b98758e997401c5f337ce306aab0ad19d32971d54453fc8188236610c",
       "preparation-receipt.json":"44b00684f7f3f2d886c58e8d3d84d97b1078c2196812473e553cde34e41fba7a",
       "lexical-seal.json":"2c4711bf85df16360952116e094b434bccb648d6e18419aab0abfa2bfc46698a",
       "aggregate-receipt.json":"c01abe335c7da0182fac90fc64b7779f8a6a88005df5b81b5d78a14ba18e94bf"}


def api():
    loc=STORE/"store_scout.py"
    spec=importlib.util.spec_from_file_location("frozen_store_trial",loc)
    store=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(store)
    dense,lex,roster=store.apis()
    for filename,pin in FILES.items():
        assert lex.digest(STORE/filename)==pin
    return store,dense,lex,roster


def freeze(lex):
    assert not LOCK.exists() and not PRIVATE.exists()
    lock={"protocol":"kam-ld06-debian-store-membership-conditional-ceiling-v1",
          "source_sha256":lex.digest(Path(__file__)),"registered_store_artifacts":FILES,
          "fixed_generic_query":list(GENERIC),"depths":list(DEPTHS),
          "original_cues":"Original signed body and verbatim query ranks from the sealed CPU store-local experiment. Use BM25/trigram ranking for fixed projections.",
          "topology":"Candidate-appearance frequency across other as-of episodes with the identical signed cutoff, per candidate, ascending and then stable opaque ID. This uses memberships only. Separate zero-cue opaque order control and fixed generic software package words. Read no labels, corpus target keys or interventions before ranking.",
          "blind_symmetric_reference":"After rank seal, reuse each original scoped membership, receipt and precomputed ranking. Score the registered target alone and its in-scope sham identity alone, with equal weight and same role assignment across both dates. The trixie same-name no-op stays outside the signed Sid scope. No label-conditioned rank changes. Compare with the registered original target and both-designated-member coverage.",
          "fiber":"Compare normalized body cue with actual candidate opaque identities, exact as-of cutoff and fixed typed scope. Joint intersections require identical observations at each cutoff. Report distinct cue/candidate fibers and maximum associated targets selectable with deterministic singleton output.",
          "profile_budget":"Count distinct IDs and normalized profile texts for the complete bodies' fixed local pools and for each matching interface's sealed BM25/trigram top64. Count width and duplicates across all 353 and by block. No vector encoding."}
    lex.write_new(LOCK,lock)


def check(lex):
    found=lex.read(LOCK)
    assert found["source_sha256"]==lex.digest(Path(__file__)) and found["registered_store_artifacts"]==FILES
    return found


def blinded(store,lex):
    return store.registered_projection(lex,"rank-inputs.json.gz")


def rank(store,lex):
    check(lex)
    inputs=blinded(store,lex)
    observations=inputs["stores"]
    request_multiplicity=Counter(scope for scope,_ in inputs["requests"].values())
    assert set(request_multiplicity)==set(observations) and set(request_multiplicity.values())=={2}
    prevalence=defaultdict(Counter)
    for cut,ordered in observations.values():
        assert ordered==sorted(set(ordered))
        prevalence[cut].update(ordered)
    types=store.local_index(lex)
    baseline={}
    for key,(cut,ordered) in observations.items():
        pool=inputs["profiles"][str(cut)]
        mean={}
        for arm in ("synopsis","metadata"):
            local=types({candidate:pool[arm][candidate] for candidate in ordered})
            mean[arm]=local.retrieve(list(GENERIC))["bm25_trigram_rrf"]
        vals={candidate:prevalence[cut][candidate]-1 for candidate in ordered}
        assert all(v>=0 for v in vals.values())
        rarity=sorted(ordered,key=lambda candidate:(vals[candidate],candidate))
        baseline[key]={"blind_opaque_order":ordered,"blind_membership_rarity":rarity,
                       "fixed_generic_synopsis":mean["synopsis"],"fixed_generic_metadata":mean["metadata"],
                       "other_cases_membership_count":vals}
    PRIVATE.mkdir(mode=0o700)
    artifact=PRIVATE/"blind-ranks.json.gz"
    pin=lex.write_new(artifact,baseline,compressed=True)
    lex.write_new(ROOT/"rank-seal.json",{"lock_sha256":lex.digest(LOCK),"ranks_sha256":pin})


def read_roles(lex,roster,store,selected):
    _,dev,pin=store.validated_input(lex,roster)
    sha=sha256()
    roles={}
    with gzip.open(dev,"rb") as incoming:
        for raw in incoming:
            sha.update(raw)
            row=json.loads(raw)
            if row["case_id"] not in selected:
                continue
            query=tuple(row["common_query"])
            sham=tuple(row["view_intervention"]["sham"][1])
            control=tuple(row["view_intervention"]["no_op"][1])
            assert query[1:]==sham[1:]==store.SCOPE and sham!=query
            assert control[:1]==query[:1] and control[1:]!=query[1:]
            roles[row["case_id"]]=(query[0],sham[0])
    assert sha.hexdigest()==pin["canonical_jsonl_sha256"] and set(roles)==set(selected)
    return roles


def score_arm(target_pairs,sham_pairs):
    assert len(target_pairs)==len(sham_pairs)
    of_two_through=lambda r,k: all(x<=k for x in r)
    n=len(target_pairs)
    stability={"target_median_worst_cutoff_rank":median(max(pair) for pair in target_pairs),
               "sham_median_worst_cutoff_rank":median(max(pair) for pair in sham_pairs)}
    for depth in DEPTHS:
        a=[of_two_through(r,depth) for r in target_pairs]
        b=[of_two_through(r,depth) for r in sham_pairs]
        neither=sum(not any(pair) for pair in zip(a,b,strict=True))
        both=sum(x and y for x,y in zip(a,b,strict=True))
        stability[str(depth)]={"target_both_dates":sum(a),"sham_both_dates":sum(b),
                               "blind_symmetric_role_assignments_correct":sum(a)+sum(b),
                               "blind_symmetric_role_assignments_total":2*n,
                               "both_designated_names_recovered":both,
                               "any_designated_name_recovered":n-neither}
    return stability


def rank_pair(order,identity,width):
    return order.index(identity)+1 if identity in order else width+1


def budget(inputs,labels,sealed):
    cohorts=dict(labels)
    budget_by_phase={}
    for phase in ["all",*sorted(set(row["block"] for row in cohorts.values()))]:
        selected=[row for row in cohorts.values() if phase=="all" or phase==row["block"]]
        out={}
        for interface in ("synopsis","metadata"):
            indexes={"full":(set(),set()),"top_64_lexical":(set(),set())}
            rows=Counter()
            for case in selected:
                for view in case["pair"]:
                    key,_=inputs["requests"][view["body"]]
                    cut,broad=inputs["stores"][key]
                    compact=sealed[view["body"]]["ranks"][interface]["result"]["bm25_trigram_rrf"][:64]
                    assert set(compact)<=set(broad)
                    for lane,ordered in (("full",broad),("top_64_lexical",compact)):
                        ids,profiles=indexes[lane]
                        ids.update(ordered)
                        for candidate in ordered:
                            words=inputs["profiles"][str(cut)][interface][candidate][0]
                            profiles.add(sha256(" ".join(words).encode("utf-8")).hexdigest())
                            rows[lane]+=1
            out[interface]={lane:{"candidate_appearances":rows[lane],"unique_opaque_candidates":len(a),"unique_exact_profile_text":len(b)}
                            for lane,(a,b) in indexes.items()}
        budget_by_phase[phase]={"paired_episodes":len(selected),"interfaces":out}
    return budget_by_phase


def score(store,dense,lex,roster,out):
    check(lex)
    path=PRIVATE/"blind-ranks.json.gz"
    seal=lex.read(ROOT/"rank-seal.json")
    assert seal["lock_sha256"]==lex.digest(LOCK) and seal["ranks_sha256"]==lex.digest(path)
    topology=lex.read_gzip(path)
    old,_=store.verified_outputs(lex,"lexical","lexical-results.json.gz")
    records=old["results"]
    labels=store.registered_projection(lex,"labels.json.gz")
    typed=store.registered_projection(lex,"typed-inputs.json.gz")
    roles=read_roles(lex,roster,store,labels)
    inputs=blinded(store,lex)
    assert set(topology)==set(inputs["stores"])
    output={}
    for block in sorted({row["block"] for row in labels.values()}):
        targets,shams=defaultdict(list),defaultdict(list)
        narrow,wides,per_cutoff=Counter(),Counter(),defaultdict(Counter)
        roles_inside_prevalence={"target":[],"sham":[]}
        n=0
        for case,row in labels.items():
            if row["block"]!=block:
                continue
            n+=1
            narrow_key,wid_key=[],[]
            actual,foil=defaultdict(list),defaultdict(list)
            for view in row["pair"]:
                scope,words=inputs["requests"][view["body"]]
                cut,visible=inputs["stores"][scope]
                wid=(cut,tuple(words),tuple(visible))
                per_cutoff[cut][wid]+=1
                narrow_key.append((cut,tuple(words)))
                wid_key.append(wid)
                prior=typed[view["typed"]]
                assert roles[case][0]==prior["canonical_name"]
                gold=prior["registry"][roles[case][0]]
                other=prior["registry"][roles[case][1]]
                assert gold==view["target"] and other!=gold and set((gold,other))<=set(visible)
                compare=dict(topology[scope])
                strength=compare.pop("other_cases_membership_count")
                roles_inside_prevalence["target"].append(strength[gold])
                roles_inside_prevalence["sham"].append(strength[other])
                for lane in ("body","verbatim"):
                    for interface in ("synopsis","metadata"):
                        compare[f"signed_{lane}_{interface}"]=records[view[lane]]["ranks"][interface]["result"]["bm25_trigram_rrf"]
                for arm,ranked in compare.items():
                    width=view["width"]
                    actual[arm].append(rank_pair(ranked,gold,width))
                    foil[arm].append(rank_pair(ranked,other,width))
            narrow[tuple(narrow_key)]+=1
            wides[tuple(wid_key)]+=1
            for arm in actual:
                targets[arm].append(actual[arm])
                shams[arm].append(foil[arm])
        assert n and len(wides)==n and all(len(out)==n for out in per_cutoff.values())
        output[block]={"pairs":n,"cue_only_observation_fibers":len(narrow),
                       "cue_plus_actual_candidate_identity_joint_fibers":len(wides),
                       "per_cutoff_candidate_conditioned_fibers":{str(k):len(v) for k,v in per_cutoff.items()},
                       "max_joint_correct_conditional_singleton":len(wides),
                       "other_episode_membership_count_at_fixed_cutoff":{role:{"min":min(values),"median":median(values),"max":max(values)}
                                                                       for role,values in roles_inside_prevalence.items()},
                       "fixed_query_or_blind_membership_ranks":{arm:score_arm(targets[arm],shams[arm]) for arm in sorted(targets)}}
    stored_prior=ROOT.parent/"debian_gtr_dense_scout"/"restricted"
    only_query_bank_and_ranks=set(p.name for p in stored_prior.iterdir())=={"banks.json.gz","blind-queries.json.gz","ranks.json.gz"}
    assert only_query_bank_and_ranks
    lex.write_new(out,{"protocol":check(lex)["protocol"],"lock_sha256":lex.digest(LOCK),"rank_sha256":seal["ranks_sha256"],
        "blocks":output,"cached_candidate_profile_budget":budget(inputs,labels,records),
        "prior_full_corpus_dense_vectors_persisted":False,"scope":"The original eligible common contexts deliberately include target and sham records. The symmetric reference changes only the sealed scorer's role assignment. This measures association support and any writer-membership cue. It admits no true unknown, revision answer, or new model result.",
        "new_gpu_or_model_calls":0,"new_acquisition_or_natural_evaluation":0})


def main():
    assert __debug__
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","rank","score"))
    p.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    a=p.parse_args()
    store,dense,lex,roster=api()
    if a.stage=="freeze":
        freeze(lex)
    elif a.stage=="rank":
        rank(store,lex)
    else:
        score(store,dense,lex,roster,a.output)


if __name__=="__main__":
    main()
