"""Metadata-only literary source capacity. Outputs counts and pinned inputs, never author rows."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha1, sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unicodedata import category, normalize
from urllib.parse import urlsplit

from inventory import SOURCES, check, write


POINTER_SHA = "968c40c381396657a524820c8be309cb596aeb6b5d75c6b84b312a969ed81ce9"
CAPTURE_SHA = "d00045c84a597e62d7780d92728a17ee8fc1dda5f89c08724084e9f6ccd09483"
E205_CODE = "8fdc4f34a45d691973141558084ec0b555fbf1a7a2d0a13602c68f691ddc4b2d"
E205_PG19_METADATA = "fbb2fdb48522927b2e16aa52950f2afeb83c6fa8fed45f0c3dd834e9bc9b43b9"
BY = re.compile(r"\s+by\s+",re.I)
ID = re.compile(r"[1-9][0-9]*")
TITLE_BREAK = re.compile(r"[:;]",re.U)
LIFE = re.compile(r"\b(?:c\.\s*)?\d{3,4}(?:\s*[-–—]\s*\d{0,4})?\b")
PAREN = re.compile(r"\([^)]*\)")
ALIAS = re.compile(r"(?:also known as|pen name|pseudonym|real name|born)\s*[:=]?\s+(.+)",re.I)
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
INSUFFICIENT_CREDIT = {"anonymous", "anon", "various", "various authors", "unknown", "uncredited"}


@dataclass(frozen=True)
class Work:
    corpus: str
    ebook: str | None
    titles: frozenset
    full_credits: frozenset
    ambiguity_credits: frozenset
    author_code: str | None = None


def pinned(p,pin):
    raw=p.read_bytes()
    check(sha256(raw).hexdigest()==pin,"Exact metadata/protocol hash changed")
    return raw


def fold(s):
    s=normalize("NFKD",s).casefold()
    s="".join(c for c in s if category(c)!="Mn")
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def title_key(s):
    return re.sub(r"^(?:a|an|the) ","",fold(s))


def title_keys(s):
    return frozenset(k for k in (title_key(s),title_key(TITLE_BREAK.split(s,maxsplit=1)[0])) if k)


def credit_one(s):
    short=LIFE.sub("",PAREN.sub("",s)).strip(" ,")
    parts=[fold(p) for p in short.split(",")]
    parts=[p for p in parts if p and p not in SUFFIXES]
    if len(parts)>2:
        return None
    if len(parts)==2:
        surname,given=parts
        tokens=given.split()+surname.split()
    else:
        tokens=(parts[0] if parts else "").split()
        while tokens and tokens[-1] in SUFFIXES:
            tokens.pop()
        if len(tokens)<2:
            return None
        surname,given=tokens[-1]," ".join(tokens[:-1])
    full=" ".join(tokens)
    if not given or not surname or full in INSUFFICIENT_CREDIT:
        return None
    return full,surname.split()[-1]+" "+given[0]


def author_keys(s):
    aliases=[match.group(1) for p in PAREN.finditer(s) if (match:=ALIAS.match(p.group()[1:-1].strip()))]
    pieces=[v for x in (s,*aliases) if (v:=credit_one(x)) is not None]
    return (frozenset(a for a,b in pieces),frozenset(b for a,b in pieces))


def author_source(row):
    s,t=row["Surname(s)"].strip(),row["Given Name(s)"].strip()
    check(s and t,"Empty PDNC author index field")
    return author_keys(f"{s}, {t}")


def us_ebook(url):
    u=urlsplit(url.strip())
    path=re.fullmatch(r"/ebooks/([1-9][0-9]*)/?",u.path)
    if u.scheme in ("http","https") and u.hostname in ("gutenberg.org","www.gutenberg.org") and path and not u.query:
        return path.group(1)
    return None


def lines(raw):
    return csv.DictReader(StringIO(raw.decode("utf-8-sig")))


def read_authorities(args):
    pointers=json.loads(pinned(args.pointers,POINTER_SHA))
    receipt=json.loads(pinned(args.metadata/"capture-receipt.json",CAPTURE_SHA))
    check(receipt["pointer_sha256"]==POINTER_SHA and pointers["prospective_sha256"]==receipt["prospective_sha256"]==
          sha256(Path(__file__).with_name("PROSPECTIVE.md").read_bytes()).hexdigest()
          and receipt["story_text_or_annotation_bodies_opened"] is False,
          "Exact ordered metadata scope was not established")
    body_pins={x["source_class"]:x for x in receipt["bibliographic_response_pins"]}
    raw={}
    for publisher,(_,allow) in SOURCES.items():
        for n in allow:
            path=publisher+"-"+n
            b=pinned(args.metadata/path,body_pins[path]["sha256"])
            ref=pointers["publishers"][publisher]["allowlisted_blobs"][n]
            check(len(b)==ref["bytes"]==body_pins[path]["bytes"]
                  and sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==ref["git_blob_sha1"],"Exact Git blob differs")
            raw[path]=b
    return pointers,receipt,raw


def litbank_works(raw):
    text=raw.decode("utf-8")
    check("Creative Commons Attribution 4.0 International License" in text and
          "Speaker labels are identical to those in the `coref/` section" in text,
          "Publisher license or direct speaker-coref identity statement missing")
    section=text.split("## Corpus",1)[1].split("\n## ",1)[0]
    work=[]
    for line in section.splitlines():
        data=[x.strip() for x in line.strip().strip("|").split("|")]
        if not data or not ID.fullmatch(data[0]):
            continue
        check(len(data)==4 and re.fullmatch(r"[0-9]{4}",data[1]) is not None and data[2] and data[3],
              "Malformed publisher bibliography row")
        full,alias=author_keys(data[2])
        work.append(Work("litbank",data[0],title_keys(data[3]),full,alias))
    check(len(work)==len({x.ebook for x in work})==100,"Original LitBank 100 source identity census changed")
    return work


def pdnc_works(blobs):
    desc=blobs["pdnc-ReadMe.md"].decode("utf-8")
    check("CC-BY 4.0" in desc and all("`"+f+"`" in desc for f in ("speaker","referringExpression","quoteByteSpans")),
          "Publisher license or declared quote source schema missing")
    auth=list(lines(blobs["pdnc-PDNC-Author-Index.csv"]))
    authors={r["Author Code"].strip():author_source(r) for r in auth}
    check(len(authors)==len(auth) and "" not in authors,"Duplicate or empty declared author key")
    work=[]; codes=set(); author_codes=set(); translators=set()
    viaf=sum(bool(row["VIAF"].strip()) for row in auth)
    for row in lines(blobs["pdnc-PDNC-Novel-Index.csv"]):
        novel=row["Novel Code"].strip()
        a=row["Author Code"].strip()
        tr=row["Translator Code"].strip()
        check(novel and novel not in codes and a in authors and (not tr or tr in authors),"Broken publisher novel role join")
        codes.add(novel)
        author_codes.add(a)
        if tr:
            translators.add(tr)
        full,alias=authors[a]
        work.append(Work("pdnc",us_ebook(row["Source"]),title_keys(row["Novel Title"]),full,alias,a))
    check(len(work)==28 and len(author_codes)==19,"Pinned expanded PDNC inventory must reproduce")
    return work,{"declared_author_index_rows":len(authors),"novel_author_codes_used":len(author_codes),
                 "separately_declared_translator_codes":len(translators),"author_rows_with_viaf":viaf,
                 "non_US_Gutenberg_source_rows":sum(w.ebook is None for w in work)}


def previous(args):
    script=args.e205/"capacity_receipt.py"
    pinned(script,E205_CODE)
    spec=spec_from_file_location("e221_e205_prior",script)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    old=module.old_maps(SimpleNamespace(e160=args.e160,e176=args.e176,archive=args.archive))
    ids=old["known"]
    raw=pinned(args.e205/"author-metadata-v1"/"author-metadata-private.csv",E205_PG19_METADATA)
    seen=set(); title=set(); credits=set(); ambiguous=set(); known_credit=0
    for key,display,year,url in csv.reader(StringIO(raw.decode("utf-8-sig"))):
        check(ID.fullmatch(key) and key not in seen and year.isdigit() and us_ebook(url)==key,
              "Old release identity mapping changed")
        seen.add(key)
        if key not in ids:
            continue
        split=BY.split(display)
        name,by=split if len(split)==2 else (display,"")
        title.update(title_keys(name))
        full,alias=author_keys(by)
        known_credit+=bool(full)
        credits.update(full)
        ambiguous.update(alias)
    return {"publisher_ids":seen,"historically_reserved_ids":ids,"historically_reserved_titles":title,
            "historically_reserved_credits":credits,"ambiguous_historical_credits":ambiguous,
            "counts":{"known_prior_unique_ebook_ids":len(ids),"known_prior_ebook_ids_in_PG19_metadata":len(seen&ids),
                      "known_prior_in_PG19_with_parseable_display_credit":known_credit,
                      "known_prior_in_PG19_without_parseable_display_credit":len(seen&ids)-known_credit,
                      "known_prior_outside_PG19_metadata":len(ids-seen),"independent_author_credit_authority_available_for_all":False},
            "historic_six_source_manifest_pins":old["six_pins"]}


def components(works,weak=False):
    parent=list(range(len(works)))
    seen={}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for i,x in enumerate(works):
        keys=[("title",t) for t in x.titles]+[("author",a) for a in x.full_credits]
        if x.ebook:
            keys.append(("ebook",x.ebook))
        if x.author_code:
            keys.append((x.corpus+"-author-id",x.author_code))
        if weak:
            keys.extend(("possible-author",a) for a in x.ambiguity_credits)
        for k in keys:
            j=seen.setdefault(k,i)
            parent[find(j)]=find(i)
    d=defaultdict(list)
    for i,x in enumerate(works):
        d[find(i)].append(x)
    return list(d.values())


def filter_reasons(x,old,weak):
    reasons=set()
    if x.ebook in old["historically_reserved_ids"]:
        reasons.add("exact_ebook")
    if x.titles & old["historically_reserved_titles"]:
        reasons.add("normalized_title")
    if x.full_credits & old["historically_reserved_credits"]:
        reasons.add("normalized_full_credit")
    if weak and x.ambiguity_credits & old["ambiguous_historical_credits"]:
        reasons.add("possible_surname_given_initial_credit")
    return reasons


def capacity(works,old,weak):
    groups=components(works,weak)
    reasons={name:0 for name in ("exact_ebook","normalized_title","normalized_full_credit","possible_surname_given_initial_credit")}
    exclusive=reasons.copy()
    admitted=[]; excluded=0
    for group in groups:
        flags=set().union(*(filter_reasons(x,old,weak) for x in group))
        for flag in flags:
            reasons[flag]+=1
        if len(flags)==1:
            exclusive[next(iter(flags))]+=1
        if flags:
            excluded+=1
            continue
        if not all(x.full_credits or x.author_code for x in group):
            continue
        admitted.append(group)
    n=len(admitted)
    dev=min(12,n-24) if n>=32 else 0
    return {"works":len(works),"works_with_exact_US_Gutenberg_id":sum(w.ebook is not None for w in works),
            "publisher_PG19_exact_id_overlap_works":sum(w.ebook in old["publisher_ids"] for w in works),
            "registered_prior_direct_exact_id_touching_works":sum(w.ebook in old["historically_reserved_ids"] for w in works),
            "metadata_components":len(groups),"metadata_components_touched_known_prior":excluded,
            "metadata_components_missing_author_identity_after_prior_exclusion":len(groups)-excluded-n,
            "direct_or_family_propagated_known_prior_exclusion_components_by_channel":reasons,
            "components_excluded_by_only_one_channel":exclusive,
            "eligible_metadata_component_ceiling":n,
            "eligible_components_with_one_work":sum(len(x)==1 for x in admitted),
            "multi_publisher_components_before_exclusion":sum(len({w.corpus for w in g})>1 for g in groups),
            "multi_publisher_components_after_exclusion":sum(len({w.corpus for w in g})>1 for g in admitted),
            "registered_metadata_floor_possible":n>=32,"illustrative_policy_dev_held_cap_if_source_later_qualifies":[dev,min(36,n-dev)] if dev else None}


def main(args):
    pointers,receipt,blobs=read_authorities(args)
    lit=litbank_works(blobs["litbank-README.md"])
    pd,body=pdnc_works(blobs)
    prev=previous(args)
    packs=[("litbank",lit),("pdnc",pd),("union",lit+pd)]
    strict={k:capacity(w,prev,False) for k,w in packs}
    weak={k:capacity(w,prev,True) for k,w in packs}
    pd_titles=set().union(*(x.titles for x in pd))
    pd_names=set().union(*(x.full_credits for x in pd))
    id_overlap={x.ebook for x in lit}&{x.ebook for x in pd}
    facts={"study":"e221-literary-speaker-metadata-capacity-v1", "immutable_publisher_commits":
           {k:v["commit_sha1"] for k,v in pointers["publishers"].items()},"transported_metadata_bytes":receipt["total_authority_bytes"],
           "both_publisher_release_CC_BY_4_0":True,"pdnc_source_schema_counts":body,
           "cross_publisher_exact_US_Gutenberg_shared_ids":len(id_overlap),
           "litbank_works_touching_pdnc_normalized_titles":sum(bool(w.titles&pd_titles) for w in lit),
           "litbank_works_touching_pdnc_normalized_full_credits":sum(bool(w.full_credits&pd_names) for w in lit),
           "historical_known_exclusion_metadata":prev["counts"],"historic_six_source_manifest_sha256":prev["historic_six_source_manifest_pins"],
           "exact_metadata_grouping":strict,"surname_given_initial_ambiguity_sensitivity":weak,
           "required_dev_held_author_components":[8,24],"capacity_decision":
              "necessary-metadata-floor-met-identity-and-annotation-admission-pending" if strict["union"]["registered_metadata_floor_possible"] else "stop-below-registered-metadata-floor",
           "LAMBADA_release_recovered_work_ids_available":False,"source_work_alias_independence_certified":False,
           "native_quote_attribution_or_evidence_geometry_audited":False,"benchmark_rows_built":False,
           "story_bodies_source_annotations_labels_weights_or_model_results_opened":False,"raw_rows_exported":False,
           "pointer_sha256":POINTER_SHA,"capture_receipt_sha256":CAPTURE_SHA,"prior_e205_code_sha256":E205_CODE,
           "prior_publisher_PG19_bibliography_sha256":E205_PG19_METADATA,"census_code_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    print(write(args.output,facts))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("pointers","metadata","e205","e160","e176","archive","output"):
        p.add_argument("--"+name,required=True,type=Path)
    main(p.parse_args())
