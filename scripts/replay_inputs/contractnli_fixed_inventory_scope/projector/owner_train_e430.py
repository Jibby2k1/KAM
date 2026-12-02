"""Owner-only official train partition, with a private key alongside each blind role."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import hmac
import os
import stat
import sys

from project_tokens_e430 import (EVAL, HERE, PRIOR_TRAIN_COUNT, PROSPECT, TRAIN_STAGE, TRAIN_VERIFIER_STAGE, digest, json_bytes,
                                 parse_json, provenance, read, require, verify_eval_receipts, write)

SOURCE_PINS = {
    "projector.py":"a5c7f1bf40acfdb2c83e6244e29c1fd94bd041448b01ba82e832e4f30519cd29",
    "scope.py":"7ba01db992c96bfd609b8f5c486bde1c2e61bb8c18e3ad51e38576332518eb73",
    "verify_dev_parent.py":"407f77c0efe05b158da0f5cd17dd34db8dc15a0b6f1e4dc4860804c6c29b27f8",
}
for file, pin in SOURCE_PINS.items():
    read(HERE/"source_parent"/file, 128_000, pin)
sys.path.insert(0,str(HERE/"source_parent"))
from projector import groups, read_role
from scope import HYPOTHESES, TRAIN_CATALOG_PIN, TRAIN_PIN

SPLIT = "kam-e430-contractnli-whole-source-component-fit-tune-20261202-v1"


def blind_handle(nonce, domain, rank):
    return hmac.new(nonce, json_bytes([SPLIT,domain,rank]), sha256).hexdigest()


def ordinal_stats(n, gold):
    p = [0]*5
    q = [0]*5
    s = set(gold)
    require(len(s)==len(gold)>0 and all(0<=x<n for x in s), "native_positive_ordinal_geometry")
    for i in range(n):
        position=min(4,(5*i)//n)
        q[position]+=1
        p[position]+=(i in s)
    mutable=sum(0<x<y for x,y in zip(p,q,strict=True))
    return p, q, mutable


def prepare(raw, nonce, *, expected_queries=3530, floor_fit=120, floor_tune=40, independent_first=False):
    require(type(nonce) is bytes and len(nonce)==32, "private_train_nonce")
    wording, docs = read_role(raw, "train")
    if expected_queries == 3530:
        require(digest(raw)==TRAIN_PIN and digest(json_bytes(wording))==TRAIN_CATALOG_PIN,
                "original_author_training_catalog")
    components, accessions, edges = groups(docs,independent=independent_first)
    require(groups(docs,independent=not independent_first)==(components,accessions,edges), "independent_component_replay")
    eligible={g for g,component in enumerate(components)
              if any(any(choice=="Entailment" for choice,_ in docs[j].gold.values()) for j in component)}
    universe={}
    for g, component in enumerate(components):
        for j in component:
            universe[j]=g
    ordered=sorted(eligible,key=lambda g:digest(json_bytes([
        SPLIT, sorted(docs[j].native_id for j in components[g])])))
    tune=max(floor_tune,(len(ordered)+4)//5)
    assigned={"tuning":set(ordered[:tune]),"fit":set(ordered[tune:])}
    require(len(assigned["tuning"])>=floor_tune and len(assigned["fit"])>=floor_fit
            and assigned["fit"]|assigned["tuning"]==eligible and assigned["fit"].isdisjoint(assigned["tuning"]),
            "whole_source_train_component_capacity")
    roles={}
    for role,group_set in assigned.items():
        public={"components":len(group_set),"questions":0,"candidate_instances":0,"documents":0}
        blind={"study":TRAIN_STAGE,"protocol_sha256":PROSPECT,"role":role,"rows":[]}
        keys=[]
        mutable_hist=Counter()
        candidate_by_bin=[0]*5
        support_by_bin=[0]*5
        for j,doc in enumerate(docs):
            g=universe[j]
            if g not in group_set:
                continue
            h=[hid for hid in HYPOTHESES if doc.gold[hid][0]=="Entailment"]
            if not h:
                continue
            n=len(doc.spans)
            handle=blind_handle(nonce,"component",sorted(docs[k].native_id for k in components[g]))
            blind["rows"].append({"row":blind_handle(nonce,"document",doc.native_id),
                                   "text":doc.text,"spans":[list(x) for x in doc.spans],
                                   "hypotheses":[wording[k] for k in h]})
            for hid in h:
                ordinals=doc.gold[hid][1]
                keys.append({"ordinal":len(keys),"component":handle,"support_ordinals":list(ordinals)})
                positives, counts, mutable=ordinal_stats(n,ordinals)
                mutable_hist[str(mutable)]+=1
                for b in range(5):
                    candidate_by_bin[b]+=counts[b]
                    support_by_bin[b]+=positives[b]
            public["candidate_instances"]+=n*len(h)
            public["documents"]+=1
        public["questions"]=len(keys)
        raw_blind=json_bytes(blind)
        raw_key=b"".join(json_bytes(x) for x in keys)
        public.update({"reader_sha256":digest(raw_blind),"owner_support_sha256":digest(raw_key),
                       "position_bin_candidate_occurrences":candidate_by_bin,
                       "position_bin_positive_occurrences":support_by_bin,
                       "mutable_bin_count_by_query_histogram":dict(mutable_hist),
                       "query_rows_with_at_least_one_distinct_null_assignment":
                           len(keys)-mutable_hist["0"]})
        roles[role]=(public,raw_blind,raw_key)
    total=sum(side[0]["questions"] for side in roles.values())
    fit_components={row["component"] for row in decode_lines(roles["fit"][2])}
    dev_components={row["component"] for row in decode_lines(roles["tuning"][2])}
    require(total==expected_queries and fit_components.isdisjoint(dev_components)
            and len(fit_components)==roles["fit"][0]["components"]
            and len(dev_components)==roles["tuning"][0]["components"], "exact_native_entailment_denominator")
    return roles,{
        "study":TRAIN_STAGE,"protocol_sha256":PROSPECT,"official_train_sha256":digest(raw),
        "official_author_catalog_sha256":digest(json_bytes(wording)),"official_train_documents":len(docs),
        "all_train_source_components":len(components),"all_train_source_links":edges,
        "prior_training_count_verifier_sha256":PRIOR_TRAIN_COUNT,
        "cross_role_document_edges":0,"total_native_entailment_queries":total,
        "native_annotations_opened_by_source_owner":True,"external_finance_overlap_provenance":"unavailable",
        "position_bin_definition":"min(4,(5*original_candidate_ordinal)//candidate_count)",
        "official_dev_and_test_bound_by_safe_receipts_only":True,
        "official_dev_source_safe_sha256":EVAL["official-development"]["aggregate"],
        "official_test_source_safe_sha256":EVAL["official-test"]["aggregate"],
        **{r:v[0] for r,v in roles.items()},
    }


def decode_lines(b):
    import json
    return (json.loads(line) for line in b.splitlines())


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ("train","nonce","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--compare",type=Path)
    args=cli.parse_args()
    provenance()
    prior=parse_json(read(HERE/"source_safe"/"prior-train-count-verifier.safe.json",80_000,PRIOR_TRAIN_COUNT))
    require(prior["decoded_train_sha256"]==TRAIN_PIN and prior["hypothesis_annotations"]["Entailment"]==3530
            and prior["all_required_training_annotations_and_offsets_parse"] is True
            and prior["independent_train_group_partition_matches"] is True,
            "prior_train_count_verifier")
    for role in EVAL:
        short=EVAL[role]["role"]
        a=verify_eval_receipts(role,HERE/"source_safe"/f"{short}-aggregate.safe.json",
                               HERE/"source_safe"/f"{short}-verifier.safe.json")
        require(a["upstream"]["train_sha256"]==TRAIN_PIN, "held_and_development_training_reservation")
    info=args.nonce.stat(follow_symlinks=False)
    require(stat.S_ISREG(info.st_mode) and info.st_size==32 and info.st_uid==os.getuid()
            and stat.S_IMODE(info.st_mode)==0o600, "owner_nonce_custody")
    roles, safe=prepare(read(args.train,12_000_000,TRAIN_PIN),args.nonce.read_bytes(),
                        independent_first=args.compare is not None)
    receipt=json_bytes(safe)
    if args.compare is not None:
        require(read(args.compare/"train-source.safe.json",128_000,digest(receipt)) == receipt,
                "owner_train_source_replay")
        for r,(case,blind,key) in roles.items():
            require(read(args.compare/f"{r}-reader.private.json",48_000_000,case["reader_sha256"],private=True)==blind
                    and read(args.compare/"owner-keys"/f"{r}-supports.private.jsonl",8_000_000,
                             case["owner_support_sha256"],private=True)==key,
                    "exact_owner_train_attachment_replay")
        verified={"study":TRAIN_VERIFIER_STAGE,"protocol_sha256":PROSPECT,"train_source_sha256":digest(receipt),
                  "prior_training_count_verifier_sha256":PRIOR_TRAIN_COUNT,"official_train_sha256":TRAIN_PIN,
                  "independent_source_projection_exact":True,"roles":{
                    r:{k:safe[r][k] for k in
                       ("questions","candidate_instances","components","reader_sha256","owner_support_sha256")}
                    for r in roles}}
        encoded=json_bytes(verified)
        write(args.output,encoded)
        print(digest(encoded))
        return
    args.output.mkdir(mode=0o700)
    owner=args.output/"owner-keys"
    owner.mkdir(mode=0o700)
    for r,(_,blind,key) in roles.items():
        write(args.output/f"{r}-reader.private.json",blind)
        write(owner/f"{r}-supports.private.jsonl",key)
    write(args.output/"train-source.safe.json",receipt)
    print(digest(receipt))


if __name__=="__main__":
    main()
