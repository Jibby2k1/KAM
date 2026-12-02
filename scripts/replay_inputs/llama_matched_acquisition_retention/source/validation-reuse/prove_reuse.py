"""Only the frozen E176 original-validation development-archive exception."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from check_anchor_tapes import EXPECTED_ANCHOR_MANIFEST,all_staged_panels,digest,field,normalized,require

STRICT_SHA="03df65592504dfe9170f17777a7b6a2f3aa28416e7554eb582f18d899e5d3c1f"
INITIAL_SEAL="df78e4d452336c19fd8ef1e1596bea28a34a6fe1c549091a9cba9f1981d991a4"
PUB_PROJ_SHA="b764ee6da6f9305e5cc8e97c868c8b374888e3786fc0fa14eafa0c1e368fe965"
POINTER_RECEIPT="30ead723261ecae5299ae77369cf831ffe59fe0a09e095c96c0a237b87a4e678"
OLD_PAYLOADS={"wiki":"204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
              "code":"22eaacb46ed7e74d582409b85692ef63f5a43e99f9395c2eb736b5c8451422bb"}
ORIGINAL_OVERLAP={"old_wiki_development×wiki-validation":10,"old_code_development×code-validation":1}
TOKENIZER={
    "config.json":"2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
    "tokenizer.json":"c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json":"f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
    "special_tokens_map.json":"462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
}
WORD=513
TITLE=re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")


def hash_bytes(b):
    return sha256(b).hexdigest()


@dataclass(frozen=True)
class Doc:
    start: int
    content_end: int
    raw_sha256: str
    normalized_sha256: str
    wiki_family: str | None


def rebuild(domain,prepared,tok,original):
    raw=prepared.read_bytes()
    docs=raw.decode("utf-8").split("\n\x00\n")
    capacity=len(original)
    closed=np.empty(capacity,dtype="<u4")
    index=[]
    pos=0
    for text in docs:
        encoded=tok.encode(text,add_special_tokens=False)
        if not encoded:
            continue
        end=min(pos+len(encoded),capacity)
        closed[pos:end]=encoded[:end-pos]
        heading=None
        if domain=="wiki":
            heading=next((m for line in text.splitlines() if (m:=TITLE.fullmatch(line))),None)
            require(heading is not None,"Unresolved source Wiki document title")
        index.append(Doc(pos,end,hash_bytes(text.encode("utf-8")),hash_bytes(normalized(text).encode("utf-8")),
                         "article:"+normalized(heading.group(1)) if heading else None))
        pos=end
        if pos==capacity:
            break
        closed[pos]=tok.eos_token_id
        pos+=1
        if pos==capacity:
            break
    require(pos==capacity and np.array_equal(original,closed),"Failed bitwise original validation tape reconstruction")
    return index


def hits(archive,sample):
    marker=np.flatnonzero(archive[:len(archive)-WORD+1]==sample[0])
    possible=marker[(archive[marker+1]==sample[1]) & (archive[marker+2]==sample[2])]
    return [int(start) for start in possible if np.array_equal(archive[start:start+WORD],sample)]


def prove_domain(domain,original,cuts,rows,lineage,publisher):
    require(np.asarray(rows).shape==(len(lineage),WORD) and len(lineage)==12,
            "Old development row commitments are incomplete")
    starts=[x.start for x in cuts]
    seen=Counter()
    for row,lock in zip(rows,lineage,strict=True):
        require(hash_bytes(row.tobytes())==lock["window_sha256"],"Old-development independent window digest changed")
        for location in hits(original,row):
            at=bisect_right(starts,location)-1
            require(at>=0,"Repeated tokens are outside authenticated documents")
            exact=cuts[at]
            raw=lock["doc_raw_sha256"]
            family=lock["member_doc_family"]
            published=publisher.get(raw)
            require(exact.start<=location and location+WORD<=exact.content_end and
                    location-exact.start==lock["start_token"],"Match crosses document boundary or moved source offset")
            require(raw==exact.raw_sha256 and
                    lock["doc_normalized_sha256"]==exact.normalized_sha256 and
                    published is not None and published["normalized_sha256"]==exact.normalized_sha256,
                    "Repeated tokens do not authenticate the exact same publisher document bytes")
            require(published["families"]==[family] and
                    (exact.wiki_family==family if domain=="wiki" else family.startswith("repo:")),
                    "Repeated tokens do not resolve the exact same unique publisher source family")
            seen["exact_old_development_validation_scope_matches"]+=1
    return seen["exact_old_development_validation_scope_matches"]


def validate_strict(d):
    require(d["preadmission_data_seal_sha256"]==INITIAL_SEAL and
            d["anchor_token_manifest_sha256"]==EXPECTED_ANCHOR_MANIFEST and
            d["anchor_tape_audit_passed"] is False and d["old_anchor_document_family_audit_passed"] is True and
            d["old_native_archive_document_verification"]["code_validation_docs_without_exact_repository_resolution"]==0 and
            not d["old_native_archive_document_verification"]["family_or_normalized_collisions"] and
            d["models_or_outcomes_opened"] is False and d["raw_identifiers_or_tokens_exported"] is False and
            d["all_513_token_overlaps_found_by_panel_and_tape"]==ORIGINAL_OVERLAP,
            "Original strict result does not permit bounded exception verification")


def main(args):
    from transformers import AutoTokenizer

    strict=field(args.original,STRICT_SHA)
    validate_strict(strict)
    banks,lineage=all_staged_panels(args.fit_source,args.held_source,INITIAL_SEAL)
    locked=field(args.publisher_projection,PUB_PROJ_SHA)
    require(locked["publisher_pointer_receipt_sha256"]==POINTER_RECEIPT and
            locked["registered_source_body_sha256"]==OLD_PAYLOADS and
            locked["original_publisher_documents"]=={"wiki":60,"code":23107},
            "Private exact publisher metadata projection is out of scope")
    anchor=args.anchor
    spec=field(anchor/"token-manifest.json",EXPECTED_ANCHOR_MANIFEST)
    for name,expected in TOKENIZER.items():
        require(digest(anchor/"model"/name)==expected,"Registered original tokenizer asset mismatch")
    tok=AutoTokenizer.from_pretrained(anchor/"model",local_files_only=True)
    require(type(tok.eos_token_id) is int and 0<=tok.eos_token_id<128256,"Original tokenizer EOS not resolved")
    proved={}
    summaries={}
    for domain in ("wiki","code"):
        member=domain+"-validation"
        payload=anchor/"corpus"/(member+".bin")
        tokens=anchor/(member+".u32")
        entry=spec[member]
        require(digest(payload)==entry["source_sha256"] and digest(tokens)==entry["sha256"],
                "Original held-out development doc/tape transport differs")
        raw=np.memmap(tokens,dtype="<u4",mode="r")
        require(len(raw)==entry["tokens"]==strict["historical_tape_token_counts"][member] and np.max(raw)<128256,
                "Original same-domain validation tape positions mutated")
        cut=rebuild(domain,payload,tok,raw)
        et="old_"+domain+"_development"
        count=prove_domain(domain,raw,cut,banks[et],lineage[et],locked["projection"][domain])
        proved[et+"×"+member]=count
        summaries[domain]={"tape_reproduced_bitwise":True,"complete_tape_tokens":len(raw),
                           "source_document_spans_intersecting_tape":len(cut),"same_exact_source_matches":count}
    require(proved==ORIGINAL_OVERLAP,"Complete authenticated overlap census differs from the sealed original")
    out={"phase":"extension-proves-protocol-declared-old-development-validation-reuse",
         "strict_original_audit_sha256":STRICT_SHA,"preadmission_data_seal_sha256":INITIAL_SEAL,
         "publisher_projection_sha256":PUB_PROJ_SHA,"source_scope_sha256":digest(Path(__file__).with_name("SCOPE.md")),
         "source_checker_sha256":digest(Path(__file__)),
         "original_anchor_manifest_sha256":EXPECTED_ANCHOR_MANIFEST,
         "original_held_document_family_guard_passed":True,"exact_archive_scope_and_document_bindings":summaries,
         "permitted_original_validation_development_matches":proved,
         "other_prospective_historical_token_overlap_count":0,
         "no_model_outcomes_or_weights_read":True,"raw_document_positions_or_rows_exported":False}
    with args.output.open("x") as s:
        json.dump(out,s,indent=2,sort_keys=True)
        s.write("\n")
    print("E176 narrow original-validation development exception passed with exact original census.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("original","publisher-projection","fit-source","held-source","anchor","output"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
