"""Read-only verification on the custody host. Outputs counts/hashes only."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from token_overlap import Verifier, fixture

EXPECTED_ANCHOR_MANIFEST="e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90"
ROLES=("wiki","code","math")
SPLITS=("train","validation","test")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(cond,problem):
    if not cond:
        raise ValueError(problem)


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())


def field(path,sha):
    require(digest(path)==sha,"An authorized private source panel did not match its pinned digest")
    return read(path)


def verified_npy(path,pin,rows):
    require(digest(path)==pin,"Wrong locked source projection")
    data=np.load(path,allow_pickle=False,mmap_mode="r")
    require(data.dtype==np.dtype("<u4") and data.shape==(rows,513),"Malformed selected source projection")
    return data


def all_panels(pg,old,expected_pg,expected_old):
    a=field(pg/"source-materialization.json",expected_pg)
    b=field(old/"source-capacity.json",expected_old)
    rows={}
    provenance={}
    for role,pin in a["panels"].items():
        side=pg/(("fit-dev" if role!="held" else "held")+"-private")
        rows["pg19_"+role]=verified_npy(side/(role+".npy"),pin["npy_sha256"],pin["windows"])
        lineage=field(side/(role+"-lineage.json"),pin["lineage_sha256"])
        provenance["pg19_"+role]=lineage
    for key,pin in b["old_window_custody"].items():
        domain,phase=key.split("-")
        side=old/(phase+"-private")
        rows["old_"+domain+"_"+phase]=verified_npy(side/(domain+".npy"),pin["npy_sha256"],pin["rows"])
        provenance["old_"+domain+"_"+phase]=field(side/(domain+"-lineage.json"),pin["lineage_sha256"])
    require(set(rows)=={"pg19_fit","pg19_development","pg19_held","old_wiki_development","old_code_development",
                        "old_wiki_held","old_code_held"},"Seven source roles required")
    return rows,provenance


def all_staged_panels(fit,held,expected):
    seal=field(fit/"data-seal.json",expected)
    require(digest(held/"data-seal.json")==expected and seal["fit_and_held_physically_separate"] and
            not seal["held_model_outcomes_opened"] and seal["exact_no_local_prior_window_collisions"],
            "Fit and held stages must share the same locked pre-audit source seal")
    names={
        "fit":"pg19_fit","new-dev":"pg19_development","new-held":"pg19_held",
        "old-dev-wiki":"old_wiki_development","old-dev-code":"old_code_development",
        "old-held-wiki":"old_wiki_held","old-held-code":"old_code_held",
    }
    require(set(seal["panels"])==set(names),"Wrong seven-panel source seal")
    rows={}
    provenance={}
    for name,label in names.items():
        side=held if "held" in name else fit
        other=fit if side==held else held
        require(not (other/(name+".npy")).exists(),"Private fit / held source boundaries overlap")
        entry=seal["panels"][name]
        rows[label]=verified_npy(side/(name+".npy"),entry["sha256"],entry["rows"])
        lineage=field(side/(name+"-lineage.json"),entry["lineage_sha256"])
        require(len(lineage)==entry["groups"],"Declared independent source group count differs")
        provenance[label]=lineage
    return rows,provenance

def archive_docs(anchor,manifest,provenance,code_roles):
    from hashlib import sha256

    title=re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")
    held_wiki={row["member_doc_family"] for row in provenance["old_wiki_held"]}
    held_code={row["member_doc_family"] for row in provenance["old_code_held"]}
    held_raw={row["doc_normalized_sha256"] for kind in ("old_wiki_held","old_code_held") for row in provenance[kind]}
    covered_archive={}
    code_missing=0
    collision=Counter()
    for domain in ("wiki","code"):
        for split in SPLITS:
            name=domain+"-"+split
            path=anchor/"corpus"/(name+".bin")
            require(digest(path)==manifest[name]["source_sha256"],"Anchor native token document source differs")
            docs=[d for d in path.read_bytes().decode("utf-8").split("\n\x00\n") if d.strip()]
            for raw in docs:
                fp=sha256(normalized(raw).encode()).hexdigest()
                if fp in held_raw:
                    collision[name+":normalized_document"]+=1
                if domain=="wiki":
                    heading=next((m for line in raw.splitlines() if (m:=title.fullmatch(line))),None)
                    require(heading is not None,"Wiki archive lost original article title")
                    if "article:"+normalized(heading.group(1)) in held_wiki:
                        collision[name+":native_article_family"]+=1
                if domain=="code" and split=="validation":
                    # Train/test native repo families are separate by publisher. Audit
                    # exact normalized functions against all three splits regardless.
                    appeared=code_roles.get(fp,[])
                    if not appeared:
                        code_missing+=1
                    if held_code.intersection(appeared):
                        collision[name+":same_validation_repo"]+=1
            covered_archive[name]=len(docs)
    return {"archive_document_counts":covered_archive,"code_validation_docs_without_exact_repository_resolution":code_missing,
            "family_or_normalized_collisions":dict(collision),
            "scope":"Wiki article titles across train/validation/test, resolved Python repos in validation and normalized documents across all splits"}


def main(args):
    check=fixture()
    require(args.anchor_sha==EXPECTED_ANCHOR_MANIFEST,"Unexpected original E160 anchor token registry")
    if args.fit_source:
        require(args.held_source and args.source_seal_sha and not args.pg and not args.old,
                "Supply only the separated source stage with its expected seal")
        banks,provenance=all_staged_panels(args.fit_source,args.held_source,args.source_seal_sha)
    else:
        require(args.pg and args.old and args.pg_sha and args.old_sha,"Supply both authentic original local panels")
        banks,provenance=all_panels(args.pg,args.old,args.pg_sha,args.old_sha)
    manifest=field(args.anchor/"token-manifest.json",args.anchor_sha)
    require(set(manifest)=={d+"-"+s for d in ROLES for s in SPLITS},"Wrong complete historical corpus token registry")
    passed=Verifier(banks)
    matches=Counter()
    sizes={}
    for name,pin in sorted(manifest.items()):
        path=args.anchor/(name+".u32")
        require(digest(path)==pin["sha256"],"The historical token tape differs")
        array=np.memmap(path,dtype="<u4",mode="r")
        require(len(array)==pin["tokens"],"Historical exact tape length mismatch")
        sizes[name]=len(array)
        matches.update(passed.verify_sequence(array,name))
    extra={}
    if args.code_archive_repo_projection:
        mapping=field(args.code_archive_repo_projection,args.code_archive_repo_projection_sha)
        extra=archive_docs(args.anchor,manifest,provenance,mapping)
    report={"anchor_token_manifest_sha256":args.anchor_sha,
            "preadmission_data_seal_sha256":args.source_seal_sha,
            "source_manifest_sha256":{"pg19":args.pg_sha,"old":args.old_sha},
            "anchor_tape_audit_passed":not matches,
            "old_anchor_document_family_audit_passed":bool(extra) and not extra["family_or_normalized_collisions"]
              and extra["code_validation_docs_without_exact_repository_resolution"]==0,
            "old_native_archive_document_verification":extra,
            "historical_tape_token_counts":sizes,
            "all_513_token_overlaps_found_by_panel_and_tape":dict(matches),
            "prospective_rows_checked":{role:len(rows) for role,rows in banks.items()},
            "exact_positive_collision_fixture":check,"models_or_outcomes_opened":False,
            "raw_identifiers_or_tokens_exported":False}
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write("\n")
    print("All nine authorized historical tape pins and exact token comparisons verified.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for option in ("pg","old","fit-source","held-source","code-archive-repo-projection"):
        parser.add_argument("--"+option,type=Path)
    for option in ("anchor","output"):
        parser.add_argument("--"+option,type=Path,required=True)
    for option in ("pg-sha","old-sha","source-seal-sha"):
        parser.add_argument("--"+option)
    parser.add_argument("--anchor-sha",default=EXPECTED_ANCHOR_MANIFEST)
    parser.add_argument("--code-archive-repo-projection-sha")
    main(parser.parse_args())
