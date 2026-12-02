"""Freeze E223 author-family metadata commitments before opening any source annotation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_hex
import sys


E221_AGGREGATE="e1993da4cb048b91e32efcb122266b818654a75076a71daa69ec2d22fc70fd33"
E221_VERIFY="f600ab4d7c2379382bd5c08956d42b4b025f82b7b213ad82d6ac1ce60aaaace5"
PROTOCOL="ca53ce0c633adc6f3cf964bde2f97f136f04a0af312bc7ecf91c5f59b5986517"
SALT="kam-e221-literary-authors-v1"
COMMIT="3e50db0ffc033d7ccbb94f4d88f6b99210328ed8"


def digest(value):
    return sha256(value).hexdigest()


def exact(path,pin):
    raw=path.read_bytes()
    if digest(raw)!=pin:
        raise ValueError("Frozen E223 parent receipt changed")
    return raw


def rank(identifier):
    return digest((SALT+"\x1f"+str(identifier)).encode())


def write(p,data):
    raw=(json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
    with p.open("xb") as f:
        f.write(raw)
    p.chmod(0o600)
    return digest(raw)


def main(args):
    root=Path(__file__).resolve().parent
    exact(root/"PROTOCOL.md",PROTOCOL)
    receipt=json.loads(exact(args.e221/"aggregate.json",E221_AGGREGATE))
    check=json.loads(exact(args.e221/"independent-verification.json",E221_VERIFY))
    assert check["passed"] is True and check["aggregate_sha256"]==E221_AGGREGATE
    release=json.loads(exact(args.e221/"authority-pointers.json",receipt["pointer_sha256"]))
    assert release["publishers"]["litbank"]["commit_sha1"]==COMMIT
    sys.path.insert(0,str(args.e221))
    import capacity as source
    assert digest(Path(source.__file__).read_bytes())==receipt["census_code_sha256"]
    transport=json.loads(exact(args.e221/"metadata-private-v1"/"capture-receipt.json",receipt["capture_receipt_sha256"]))
    member=next(y for y in transport["bibliographic_response_pins"] if y["source_class"]=="litbank-README.md")
    works=source.litbank_works(exact(args.e221/"metadata-private-v1"/"litbank-README.md",member["sha256"]))
    old=source.previous(args)
    groups=source.components(works,True)
    excluded=unknown=0
    eligible=[]
    for group in groups:
        if any(source.filter_reasons(w,old,True) for w in group):
            excluded+=1
        elif any(not w.full_credits for w in group):
            unknown+=1
        else:
            ids=sorted((w.ebook for w in group),key=int)
            stable=ids[0]
            chosen=min(ids,key=rank)
            eligible.append({"component_numeric_key":stable,"matched_member_ebook_ids":ids,"selected_ebook_id":chosen})
    expected=receipt["surname_given_initial_ambiguity_sensitivity"]["litbank"]
    assert len(eligible)==expected["eligible_metadata_component_ceiling"]==49 and len(groups)==75 and excluded==24 and unknown==2
    ordered=sorted(eligible,key=lambda row:rank(row["component_numeric_key"]))
    development,held=ordered[:12],ordered[12:48]
    assert len(development)==12 and len(held)==36
    sets=[{i for g in phase for i in g["matched_member_ebook_ids"]} for phase in (development,held)]
    assert not sets[0]&sets[1] and not set.union(*sets)&old["historically_reserved_ids"]
    args.output.mkdir(mode=0o700)
    pins={}
    for name,rows in (("development",development),("held",held)):
        pins[name]=write(args.output/f"{name}-roster-private.json",{"role":name,"commit_nonce":token_hex(32),"families":rows})
    public={"study":"kam-e223-literal-publisher-token-geometry-v1","protocol_sha256":PROTOCOL,
            "source_publisher_commit_sha1":COMMIT,"source_publisher_root_tree_sha1":release["publishers"]["litbank"]["root_tree_sha1"],
            "parent_aggregate_sha256":E221_AGGREGATE,"parent_independent_verification_sha256":E221_VERIFY,
            "conditioned_on_within_study_author_grouping_and_known_e221_reservations":True,
            "strong_historical_author_disjointness_verified":False,"historical_reserved_ids":old["counts"]["known_prior_unique_ebook_ids"],
            "historical_unresolved_named_author_credit_count":old["counts"]["known_prior_in_PG19_without_parseable_display_credit"],
            "LAMBADA_book_ids_recovered":False,"known_e221_excluded_components":excluded,"unresolved_litbank_credits":unknown,
            "eligible_conditional_family_ceiling":len(eligible),"development_and_held_family_counts":[len(development),len(held)],
            "unassigned_author_families":1,"nonce_salted_private_roster_sha256":pins,
            "exact_scope_frozen_before_source_bytes":True,"source_annotation_bytes_opened":0,"held_annotation_opened":False,
            "preflight_metadata_or_annotation_live_requests":0}
    print(write(args.output/"roster-receipt.json",public))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("e221","e205","e160","e176","archive","output"):
        p.add_argument("--"+name,required=True,type=Path)
    main(p.parse_args())
