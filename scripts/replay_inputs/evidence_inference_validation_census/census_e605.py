"""Bound validation evidence geometry from the pinned author annotation tables."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha1, sha256
from itertools import combinations
import io
import json
import os
from pathlib import Path
import re
import stat
import unicodedata

HERE = Path(__file__).resolve().parent
CATALOG_PIN = "77d09ba87166ad4d37b1e65a5a944d4515caa4f02f1815658319a5bb86d0086d"
REVISION = "a661e8c14f973398380c8865cf2f27a535aaaf6d"
STUDY = "kam-e605-author-evidence-inference-validation-census-v2"
ROLE_NAMES = ("train", "validation", "test")
MAP = {"significantly decreased": -1, "no significant difference": 0, "significantly increased": 1}
PROMPTS = {"PMCID", "PromptID", "Intervention", "Comparator", "Outcome"}
ANNOTATIONS = {"PMCID", "PromptID", "UserID", "Valid Label", "Valid Reasoning", "Label",
               "Label Code", "Annotations", "Evidence Start", "Evidence End"}
STAGE = {"census_e605.py","fetch_e605.py","fixture_e605.py","generated.safe.json",
         "PROSPECTIVE_E602.md","source-catalog.safe.json","README.md"}
ARTIFACTS = {"annotations/annotations_merged.csv","annotations/prompts_merged.csv",
             *("annotations/splits/"+r+"_article_ids.txt" for r in ROLE_NAMES)}


def need(ok, reason):
    if not ok:
        raise ValueError("e605-"+reason)


def exact_json(raw):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj)==len(pairs), "unshadowed-json")
        return obj
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _:need(False,"finite-json"))


def digest(raw):
    return sha256(raw).hexdigest()


def git_oid(raw):
    return sha1(f"blob {len(raw)}\0".encode("ascii")+raw).hexdigest()


def read_exact(path, cap, private=False):
    need(path.is_absolute() and path.parent.resolve(strict=True)==path.parent, "canonical-source-file")
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        info=os.fstat(f.fileno())
        need(stat.S_ISREG(info.st_mode) and 0<info.st_size<=cap and
             (not private or (stat.S_IMODE(info.st_mode)==0o600 and info.st_uid==os.geteuid())), "bounded-file-mode")
        raw=f.read(cap+1)
    need(len(raw)==info.st_size,"complete-bounded-file")
    return raw


def registered(stage_pin):
    manifest=read_exact(HERE/"E605_STAGE.sha256",8192)
    need(digest(manifest)==stage_pin,"exact-stage-pin")
    seen={}
    for line in manifest.decode("ascii").splitlines():
        stamp,leaf=line.split("  ",1)
        need(leaf in STAGE and leaf not in seen,"exact-public-stage-members")
        data=read_exact(HERE/leaf,32768)
        need(digest(data)==stamp,"exact-public-stage-bytes")
        seen[leaf]=data
    need(set(seen)==STAGE and digest(seen["source-catalog.safe.json"])==CATALOG_PIN,
         "source-catalog-pinned")
    note=exact_json(seen["source-catalog.safe.json"])
    independent=note["publisher_standalone"]
    assets=independent["objects"]
    need(independent["revision"]==REVISION and independent["provider_repo"]=="jayded/evidence-inference"
         and set(assets)==ARTIFACTS and all(a["size"]>0 and re.fullmatch(r"[a-f0-9]{40}",a["git_blob_sha1"])
                                          for a in assets.values())
         and sum(a["size"] for a in assets.values())==8109301,"exact-five-asset-intake")
    return note,assets


def integer(t):
    a=t.strip()
    if re.fullmatch(r"[+-]?[0-9]{1,14}(?:\.0+)?",a):
        return int(a.split(".")[0])
    return None


def accepted_flag(t):
    return t.strip().casefold() == "true" or integer(t) == 1


def pmcid(t):
    a=t.strip()
    if not re.fullmatch(r"(?:PMC)?[0-9]{1,12}(?:\.0+)?",a):
        return None
    value=integer(a.removeprefix("PMC"))
    return value if value and value>0 else None


def parse_role(raw):
    lines=raw.decode("utf-8-sig").splitlines()
    data=[pmcid(line) for line in lines if line.strip()]
    need(all(n is not None for n in data) and len(data)==len(set(data)) and data,
         "valid-role-members-before-any-annotations")
    return set(data)


def norm(t):
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",t).casefold()))


def csv_validation_rows(raw,wanted,allowed,counters):
    reader=csv.reader(io.StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
    header=next(reader)
    need(len(header)==len(set(header)) and wanted<=set(header),"pinned-required-author-columns")
    i=header.index("PMCID")
    for row in reader:
        if not row:
            counters["empty_csv_records"]+=1
            continue
        counters["structural_csv_records"]+=1
        source=pmcid(row[i]) if len(row)>i else None
        if source is None:
            counters["malformed_role_key"]+=1
            continue
        if source not in allowed:
            counters["filtered_before_nonrole_field_access"]+=1
            continue
        counters["validation_role_records"]+=1
        if len(row)!=len(header):
            counters["malformed_validation_row_width"]+=1
            continue
        yield source, dict(zip(header,row))


def interval_disjoint(x,y):
    return x[1]<y[0] or y[1]<x[0]


def co_cited(group):
    return any(interval_disjoint(a,b) for a,b in combinations(tuple(group),2))


def potential(a,b):
    ap=[x for group in a for x in group]
    bp=[x for group in b for x in group]
    return any(interval_disjoint(x,y) for x in ap for y in bp)


def one_article(identities):
    strict = strong = disjoint_strict = disjoint_strong = False
    multi = [tuple(g for g in groups if co_cited(g)) for _,groups in identities]
    for i,j in combinations(range(len(identities)),2):
        (left, l), (right, r) = identities[i], identities[j]
        if left == right:
            continue
        strict = True
        disjoint_strict |= potential(l, r)
        if multi[i] and multi[j]:
            strong = True
            disjoint_strong |= potential(multi[i], multi[j])
        if disjoint_strong:
            break
    return strict, strong, disjoint_strict, disjoint_strong


def qualify(roles,prompts_raw,annotations_raw):
    need(all(roles[i].isdisjoint(roles[j]) for i,j in combinations(ROLE_NAMES,2)),
         "literal_author_article_roles_disjoint")
    validation=roles["validation"]
    prc,arc,pc=Counter(),Counter(),Counter()
    prompts={}
    ambiguous=set()
    prompt_count=0
    prompt_article_roles=set()
    for pmc,row in csv_validation_rows(prompts_raw,PROMPTS,validation,prc):
        pid=integer(row["PromptID"])
        if pid is None or pid<0:
            prc["invalid_prompt_identity"]+=1
            continue
        prompt_count += 1
        prompt_article_roles.add(pmc)
        if pid in prompts:
            ambiguous.add(pid)
        x,y,z=(norm(row[field]) for field in ("Intervention","Comparator","Outcome"))
        if not all((x,y,z)):
            prc["empty_normalized_ico"]+=1
            x=y=z=""
        prompts[pid]=(pmc,(tuple(sorted((x,y))),z))
    prc["validation_prompt_ids_unique_count"]=len(prompts)
    prc["duplicate_validation_prompt_ids"]=len(ambiguous)
    joined=defaultdict(lambda:defaultdict(set))
    accepted_outcomes=defaultdict(set)
    annotation_article_roles=set()
    for pmc,row in csv_validation_rows(annotations_raw,ANNOTATIONS,validation,arc):
        annotation_article_roles.add(pmc)
        pid=integer(row["PromptID"])
        if pid not in prompts or pid in ambiguous:
            arc["missing_or_ambiguous_validation_prompt"]+=1
            continue
        if prompts[pid][0] != pmc:
            arc["validation_pmcid_join_mismatch"]+=1
            continue
        if not prompts[pid][1][1]:
            arc["prompt_ico_unresolved"]+=1
            continue
        if not accepted_flag(row["Valid Label"]) or not accepted_flag(row["Valid Reasoning"]):
            arc["both_valid_flags_not_one"]+=1
            continue
        label=norm(row["Label"])
        code=integer(row["Label Code"])
        if code not in (-1,0,1) or label=="invalid prompt" or (label in MAP and MAP[label]!=code):
            arc["invalid_or_conflicting_declared_outcome"]+=1
            continue
        user=row["UserID"].strip()
        if not user:
            arc["missing_co_citation_group"]+=1
            continue
        first,last=(integer(row[k]) for k in ("Evidence Start","Evidence End"))
        if first is None or last is None or first<0 or first>last or not row["Annotations"].strip():
            arc["empty_bad_or_sentinel_inclusive_interval"]+=1
            continue
        co_citations=joined[pid][user,code]
        interval=(first,last)
        if interval in co_citations:
            arc["duplicate_interval_in_same_co_citation_group"]+=1
        co_citations.add(interval)
        accepted_outcomes[pid].add(code)
        arc["potential_validation_annotation_rows"]+=1

    article_groups=defaultdict(list)
    for pid,groups in joined.items():
        if len(accepted_outcomes[pid])!=1:
            pc["accepted_outcome_conflict"]+=1
            continue
        loc,identity=prompts[pid]
        options=tuple(tuple(sorted(positions)) for positions in groups.values())
        article_groups[loc].append((identity,options))
        pc["potential_prompt_groups"]+=1
        pc["has_multisland_co_citation"]+=any(co_cited(s) for s in options)
    upper=[one_article(ids) for ids in article_groups.values()]
    strict, strong, disjoint, disjoint_strong = (sum(v[i] for v in upper) for i in range(4))
    need(0 <= strong <= strict <= len(validation) and
         0 <= disjoint_strong <= min(strong, disjoint) <= disjoint <= strict,
         "nested_interval_opportunity_bounds")
    return {"literal_article_role_counts":{r:len(p) for r,p in roles.items()},
            "validation_articles_with_prompt_rows":len(prompt_article_roles),
            "validation_articles_with_annotation_rows":len(annotation_article_roles),
            "validation_unique_prompt_ids":len(prompts),"validation_original_prompt_rows_with_id":prompt_count,
            "validation_prompt_dispositions":dict(prc), "validation_annotation_dispositions":dict(arc),
            "validation_verified_flag_group_counts":dict(pc),"articles_with_any_potential_prompt":len(article_groups),
            "optimistic_strict_upper":strict, "optimistic_strong_upper":strong,
            "optimistic_disjoint_coordinate_strict":disjoint,
            "optimistic_disjoint_coordinate_strong":disjoint_strong}


def run(args):
    meta,fixed=registered(args.stage_sha256)
    base=args.input
    need(base.is_absolute() and base.resolve(strict=True)==base and base.is_dir()
         and not base.stat().st_mode&0o077,"owner-local-intake-folder")
    raw,proof={},{}
    for name,f in fixed.items():
        data=read_exact(base/name,f["size"],private=True)
        need(len(data)==f["size"] and git_oid(data)==f["git_blob_sha1"],"pinned-five-owner-artifacts")
        raw[name]=data
        proof[name]={"bytes":len(data),"git_blob_sha1":f["git_blob_sha1"],"sha256":digest(data)}
    roles={r:parse_role(raw["annotations/splits/"+r+"_article_ids.txt"]) for r in ROLE_NAMES}
    result=qualify(roles,raw["annotations/prompts_merged.csv"],raw["annotations/annotations_merged.csv"])
    paper=meta["author_2020_table13"]
    actual={**result, "paper_table13_article_counts_match":all(len(roles[r])==paper[r+"_articles"] for r in ROLE_NAMES),
            "paper_table13_validation_prompt_count_matches":result["validation_unique_prompt_ids"]==paper["validation_prompts"]}
    actual["validation_interval_gate_passed"]=result["optimistic_strict_upper"]>=40 and result["optimistic_strong_upper"]>=12
    out=args.output
    need(out.is_absolute() and out.parent.resolve(strict=True)==out.parent and not out.parent.stat().st_mode&0o077
         and not out.exists(), "fresh-private-census-output")
    whole={"study":STUDY,"stage_sha256":args.stage_sha256,"source_catalog_sha256":CATALOG_PIN,
           "publisher_revision":REVISION,"role":"literal-original-validation",
           "status":"validation_interval_potential_pass" if actual["validation_interval_gate_passed"] else
                    "validation_interval_potential_stop",
           "original_author_train_test_read_only_role_ids_for_filtering":True,
           "article_bodies_loaded":False,"training_ranking_or_held_grading":False,
           "raw_clinician_fields_or_record_ids_emitted":False,"source_role_disjoint_at_literal_pmcid":True,
           "archive_exact_member_equivalence_established":False,"two_frozen_validation_floors":[40,12],
           "supersedes_schema_stopped_v1_aggregate_sha256":"c143f965ca1aec5cc9d6ef83436f0ff23d05ca0ca554af6c7c24c9bda1b84563",
           "exact_source_objects":proof,"result":actual}
    data=(json.dumps(whole,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode("ascii")
    with os.fdopen(os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600),"wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return digest(data)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    try:
        print(run(parser.parse_args()))
    except (ValueError,OSError,KeyError,csv.Error,StopIteration,TypeError) as exc:
        print(str(exc) if str(exc).startswith("e605-") else "e605-source-census-stop")
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
