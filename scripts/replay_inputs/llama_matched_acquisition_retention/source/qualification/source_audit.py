"""Finish E176 local source-only checks and physically separate phase wires."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from tokenizers import Tokenizer

from check_anchor_tapes import all_panels
from fetch_old import ROOT, RECEIPT, hash_file, require
from old_capacity import TOKENIZER_SHA, code_docs, components, write
from pg19_materialize import PRIOR, SCALE, old_catalog
from token_overlap import Verifier,fixture

PG_SHA="a8fd1c572109077461637238075d4af96f63d2f9287baac1b4d35839ffc1f79d"
OLD_SHA="473212829d0b6d0ecc1a592c5beefb89a27e4b7587e4a417389b534fef1ebdb8"
NAMES={
    "pg19_fit":"fit","pg19_development":"new-dev","pg19_held":"new-held",
    "old_wiki_development":"old-dev-wiki","old_code_development":"old-dev-code",
    "old_wiki_held":"old-held-wiki","old_code_held":"old-held-code",
}
COUNTS={"fit":(256,128),"new-dev":(32,32),"old-dev-wiki":(12,12),"old-dev-code":(12,12),
        "new-held":(96,96),"old-held-wiki":(24,24),"old-held-code":(32,32)}


def read(path):
    return json.loads(path.read_bytes())


def prior_raw_arrays(verifier):
    total=Counter()
    s=read(SCALE/"scale-input-lock.json")
    prior=read(ROOT/"metadata-v2"/"metadata-receipt.json")["pg19"]["prior_reserves"]["six_manifest_pins"]
    require(hash_file(SCALE/"scale-input-lock.json")==prior["live_scale"],"Original scale token registrar changed")
    for phase,spec in s["partitions"].items():
        raw=SCALE/(phase+".u32")
        require(hash_file(raw)==spec["sha256"],"Historical prepared scale token file mismatch")
        width=(s["train_context"] if phase=="train" else s["score_context"])+1
        tape=np.memmap(raw,dtype="<u4",mode="r")
        require(len(tape)==width*spec["windows"],"Historical scale geometry differs")
        for row in tape.reshape(-1,width):
            total.update(verifier.verify_sequence(row,"historical_scale_"+phase))
    snapshot=PRIOR/"private-source-v1"
    a=read(snapshot/"fit"/"source-preparation.json")
    require(hash_file(snapshot/"fit"/"source-preparation.json")==hash_file(snapshot/"held"/"source-preparation.json"),
            "E160 local separated source pre-seals differ")
    for phase,desc in a["panels"].items():
        p=snapshot/("held" if phase=="held" else "fit")/(phase+".npy")
        require(hash_file(p)==desc["sha256"],"E160 historical source array mismatch")
        rows=np.load(p,mmap_mode="r",allow_pickle=False)
        require(rows.dtype==np.dtype("<u4") and rows.shape==(desc["rows"],513),"E160 committed source shape differs")
        for row in rows:
            total.update(verifier.verify_sequence(row,"historical_e160_"+phase))
    return total


def prior_nonaligned_replay(verifier,tokenizer):
    blocked,known,books,_,_=old_catalog()
    physical=Counter()
    checked=Counter()
    ignored=Counter()
    require(len(blocked)==len(books)==469,"Incomplete previously registered PG-19 bodies")
    tok=Tokenizer.from_file(str(tokenizer))
    for author,spans in known.items():
        old=[v for v in spans if v["study"]!="live_scale"]
        if not old:
            continue
        p,stamp=books[author]
        raw=p.read_bytes()
        require(sha256(raw).hexdigest()==stamp,"Previously authenticated original edition changed")
        tape=np.asarray(tok.encode(raw.decode("utf-8",errors="replace"),add_special_tokens=False).ids,dtype="<u4")
        for info in old:
            begin,end=info["span"]
            label="historical_"+info["study"]
            require(0<=begin<end<=len(tape),"Verified historical span exceeds exact source edition")
            if end-begin<513:
                ignored[label]+=1
            else:
                physical.update(verifier.verify_sequence(tape[begin:end],label))
                checked[label]+=1
    return physical,checked,ignored


def code_archive_projection():
    records=list(code_docs(ROOT/"old-payloads-private"/"code.parquet"))
    declared=components(records)
    by_hash=defaultdict(set)
    for row in records:
        by_hash[row.norm_sha].add(row.family)
        by_hash[row.norm_sha].add(declared[row.family])
    return {k:sorted(v) for k,v in by_hash.items()}


def make(out,tokenizer):
    require(hash_file(tokenizer)==TOKENIZER_SHA and fixture(),"Original tokenizer or exact matcher fixture differs")
    pg=ROOT/"pg19-v1"
    old=ROOT/"old-v1"
    banks,provenance=all_panels(pg,old,PG_SHA,OLD_SHA)
    exact=[sha256(row.tobytes()).hexdigest() for rows in banks.values() for row in rows]
    require(len(exact)==len(set(exact))==464,"Exact token windows repeated within new panels")
    auditor=Verifier(banks)
    overlap=prior_raw_arrays(auditor)
    more,checked,ignored=prior_nonaligned_replay(auditor,tokenizer)
    overlap.update(more)
    require(not overlap,"Prospective token windows collide with a verified historical source span")
    out.mkdir(mode=0o700)
    fit=out/"source-private-fit"
    held=out/"source-private-held"
    prep=out/"anchor-source-audit-private"
    for p in (fit,held,prep):
        p.mkdir(mode=0o700)
    code_map=prep/"code-archive-repo-projection.json"
    write(code_map,code_archive_projection())
    local_report={"study":"kam-e176-native-matched-acquisition-retention-v1",
                  "prior_unaligned_exhaustive_comparison_positions":dict(auditor.scope),
                  "prior_retokenized_registered_windows":dict(checked),
                  "prior_registered_windows_shorter_than_513":dict(ignored),
                  "prior_local_raw_token_collisions":dict(overlap),
                  "new_complete_exact_windows":len(exact),"cross_new_panel_exact_token_collisions":0,
                  "old_publisher_payload_sha256":read(old/"source-capacity.json")["registered_source_body_sha256"],
                  "code_validation_metadata_projection_sha256":hash_file(code_map),
                  "no_model_or_protected_anchor_access_locally":True}
    local=out/"local-source-audit.json"
    write(local,local_report)
    panels={}
    for label,array in banks.items():
        name=NAMES[label]
        side=held if "held" in name else fit
        path=side/(name+".npy")
        with path.open("xb") as handle:
            np.save(handle,array,allow_pickle=False)
        path.chmod(0o600)
        line=side/(name+"-lineage.json")
        write(line,provenance[label])
        rows,groups=COUNTS[name]
        require(array.shape==(rows,513) and len(provenance[label])==groups,"Fixed source cohort group geometry changed")
        panel={"rows":rows,"groups":groups,"targets":rows*512,"sha256":hash_file(path),
               "lineage_sha256":hash_file(line),"scope":"publisher-train, experimentally blocked" if label.startswith("pg19")
                else "publisher validation article" if "wiki" in label else "publisher validation Python repository"}
        panels[name]=panel
    seal={"study":"kam-e176-native-matched-acquisition-retention-v1",
          "source_protocol_sha256":hash_file(ROOT/"PROTOCOL.md"),"panels":panels,
          "source_metadata_sha256":RECEIPT,"pg19_materialization_sha256":PG_SHA,"old_capacity_sha256":OLD_SHA,
          "local_source_audit_sha256":hash_file(local),"source_phase":"local-source-locked-before-anchor-audit",
          "fit_and_held_physically_separate":True,"dtype":"<u4","tokens_per_row":513,"targets_per_row":512,
          "no_shared_known_author_ids":True,"exact_no_local_prior_window_collisions":True,
          "exact_no_cross_panel_token_window_collisions":True,"old_group_capacity_passed":True,
          "anchor_tape_audit_passed":False,"old_anchor_document_family_audit_passed":False,
          "held_model_outcomes_opened":False,"independent_source_groups_only":True}
    for boundary in (fit,held):
        write(boundary/"data-seal.json",seal)
    print("E176 source-only seven physical panel cuts, local historical exact comparisons passed.",
          {k:(v["rows"],v["groups"]) for k,v in panels.items()})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    a=p.parse_args()
    make(a.out,a.tokenizer)
