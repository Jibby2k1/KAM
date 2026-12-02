"""Owner-local MMDocIR annotation-only census. Never emits publisher rows."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException
from hashlib import sha1, sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import unicodedata

import json_alt_e458 as independent


ROOT=Path(__file__).resolve().parent
MANIFEST="E458_ANNOTATION_STAGE.sha256"
ROSTER={"qualify_e458.py","fetch_e458.py","json_alt_e458.py","PROSPECTIVE_ANNOTATION_E458.md","HANDOFF_ANNOTATION_E458.md",
        "fixture_e458.py","GENERATED_ANNOTATION_E458.safe.json","PUBLISHER_METADATA_E458.safe.json"}
STUDY="kam-mmdocir-annotation-capacity-e458-v1"
REVISION="bdcb36ecb3eee73667180ee3fb24fe433f6dd2a4"
ITEM="MMDocIR_annotations.jsonl"
URL=f"https://huggingface.co/datasets/MMDocIR/MMDocIR_Evaluation_Dataset/raw/{REVISION}/{ITEM}"
BODY_BYTES=770337
GIT_BLOB="28a442c4b30009de689edd41b856f7bd49453e16"
MAX_WIRE=1_048_576
DOC_KEYS={"doc_name","domain","page_indices","questions"}
Q_KEYS={"Q","A","type","page_id","layout_mapping"}
LABEL_KEYS={"page","page_size","bbox"}
SPELLINGS={"layout_indices":"author_code","layout_indinces":"data_card"}
COUNT_BITS={"layout","strong_layout","page","strong_page","text_hint_layout","text_hint_strong_layout",
            "text_possible_layout","text_possible_strong_layout",
            "layout_without_conflicting_question_variants_or_coordinate_warnings",
            "strong_layout_without_conflicting_question_variants_or_coordinate_warnings"}
PIN=re.compile(r"[a-f0-9]{64}\Z")
HEADER_NAME=re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
HTTP_OK=re.compile(r"HTTP/(?:1\.[01]|2|3) 200(?:[ \t]+[\x20-\x7e]*)?\Z")
BOUND_HEADERS={"content-length","etag","x-repo-commit","content-type","content-encoding","location","transfer-encoding"}


@dataclass(frozen=True)
class Profile:
    documents: int=313
    questions: int=1658
    page_inventory: int=20395
    layout_inventory: int=170338
    minimum_components: int=200
    minimum_strong_components: int=60


NATIVE=Profile()


@dataclass(frozen=True)
class Question:
    wording: str
    mode: str
    pages: frozenset
    layouts: frozenset
    page_label_rows: int
    layout_label_rows: int
    coordinate_warnings: int
    cross_granularity_disagreements: int


@dataclass(frozen=True)
class Document:
    name: str
    component: str
    pages: tuple
    layouts: tuple
    spelling: str
    questions: tuple


class Stop(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise Stop(reason)


def encode(value):
    return (json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode("ascii")


def digest(raw):
    return sha256(raw).hexdigest()


def git_blob(raw):
    return sha1(f"blob {len(raw)}\0".encode("ascii")+raw).hexdigest()


def object_items(pairs):
    result={}
    for key,value in pairs:
        need(key not in result,"json-duplicate-field")
        result[key]=value
    return result


def number(raw):
    need(len(raw)<=96,"json-number-width")
    return Decimal(raw)


def integer(raw):
    need(len(raw)<=96,"json-number-width")
    return int(raw)


def constant(_):
    raise Stop("nonfinite-json")


def std_parse(text):
    return json.loads(text,parse_float=number,parse_int=integer,parse_constant=constant,object_pairs_hook=object_items)


def strict_equal(a,b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys()==b.keys() and all(strict_equal(value,b[k]) for k,value in a.items())
    if type(a) is list:
        return len(a)==len(b) and all(strict_equal(x,y) for x,y in zip(a,b,strict=True))
    return a==b


def parse_both(line):
    try:
        text=line.decode("utf-8")
        material=std_parse(text)
        second=independent.parse(text)
    except (UnicodeError,DecimalException,ValueError,RecursionError) as error:
        if isinstance(error,Stop):
            raise
        raise Stop("json-grammar-or-utf8") from None
    need(strict_equal(material,second),"independent-json-parser-agreement")
    return material


def structural_text(value, width, *, required=True):
    need(type(value) is str and len(value)<=width and (not required or bool(value.strip()))
         and all(not (0xd800<=ord(c)<=0xdfff or c=="\0") for c in value),"document-or-question-text-shape")
    return value


def clean_key(value):
    return " ".join(unicodedata.normalize("NFKC",value).casefold().split())


def tag(value):
    v=clean_key(value)
    # Only explicit common author spellings count as hints. Arbitrary modality strings remain unknown.
    if v in {"text","text only","text-only"}:
        return "text"
    if v in {"image","table","layout","meta","layout/meta","layout or meta","image only","table only"}:
        return "nontext"
    return "unknown"


def row_range(value,ceiling):
    need(type(value) is list and len(value)==2 and all(type(i) is int for i in value)
         and 0<=value[0]<=value[1]<ceiling,"original-inclusive-carrier-row-range")
    return tuple(value)


def decimal_coord(value):
    need(type(value) in (int,Decimal),"layout-coordinate-type")
    x=Decimal(value)
    need(x.is_finite() and abs(x)<=1_000_000 and len(x.as_tuple().digits)<=32 and abs(x.as_tuple().exponent)<=32,
         "layout-coordinate-bound")
    return x


def page_code(value):
    need(type(value) is int and 0<=value<=1_000_000,"author-page-id-shape")
    return value


def box(obj):
    need(type(obj) is dict and set(obj)==LABEL_KEYS,"author-layout-label-schema")
    page=page_code(obj["page"])
    a,b=obj["page_size"],obj["bbox"]
    need(type(a) is list and len(a)==2 and type(b) is list and len(b)==4,"layout-page-size-or-bbox-geometry")
    w,h=map(decimal_coord,a)
    x0,y0,x1,y1=map(decimal_coord,b)
    need(w>0 and h>0 and x0<=x1 and y0<=y1,"layout-ordered-extent")
    # Page dimensions are documentary metadata, not part of a bounding box identity. A discrepancy
    # remains visible and provisional, without erasing any original label from the liberal ceiling.
    outside=not (0<=x0<x1<=w and 0<=y0<y1<=h)
    return (page,x0,y0,x1,y1),(w,h),outside


def question(item, local_pages, local_layouts, known_dimensions):
    provenance = {"evidence", "layoutindex"}
    need(type(item) is dict and (set(item)==Q_KEYS or set(item)==Q_KEYS | provenance),"author-question-schema")
    wording=clean_key(structural_text(item["Q"],8192))
    need(bool(wording),"normalized-question-key-empty")
    structural_text(item["A"],65536,required=False)  # Do not keep the answer in the projection.
    mode=tag(structural_text(item["type"],256))
    pages,regions=item["page_id"],item["layout_mapping"]
    need(type(pages) is list and len(pages)<=1024 and type(regions) is list and len(regions)<=1024,
         "author-label-collection-schema")
    if "evidence" in item:
        structural_text(item["evidence"],8192,required=False)
        indices=item["layoutindex"]
        need(type(indices) is list and len(indices)==len(regions) and
             all(type(i) is int and 0<=i<local_layouts for i in indices),
             "optional-layout-provenance-shape")
    page_ids=frozenset(map(page_code,pages))
    bbox=set()
    warnings=sum(p>=local_pages for p in page_ids)
    missing=0
    for label in regions:
        identity,dims,outside=box(label)
        p=identity[0]
        known_dimensions.setdefault(p,set()).add(dims)
        warnings+=int(outside)+int(p>=local_pages)
        missing+=p not in page_ids
        bbox.add(identity)
    return Question(wording,mode,page_ids,frozenset(bbox),len(pages),len(regions),warnings,missing)


def document(record,profile):
    need(type(record) is dict and DOC_KEYS<=record.keys() and len(record)==5
         and len(record.keys() & SPELLINGS.keys())==1,"author-document-schema")
    layout,=record.keys() & SPELLINGS.keys()
    row_name=structural_text(record["doc_name"],512)
    component=clean_key(row_name)
    need(bool(component),"normalized-document-key-empty")
    structural_text(record["domain"],512)
    pages=row_range(record["page_indices"],profile.page_inventory)
    layouts=row_range(record[layout],profile.layout_inventory)
    qs=record["questions"]
    need(type(qs) is list and 1<=len(qs)<=512,"author-document-question-roster")
    dims={}
    items=tuple(question(q,pages[1]-pages[0]+1,layouts[1]-layouts[0]+1,dims) for q in qs)
    disputed={p for p,variants in dims.items() if len(variants)>1}
    items=tuple(replace(q,coordinate_warnings=q.coordinate_warnings+sum(b[0] in disputed for b in q.layouts))
                for q in items)
    return Document(row_name,component,pages,layouts,SPELLINGS[layout],items)


def partition(ranges,total):
    next_at=0
    for lo,hi in sorted(ranges):
        need(lo==next_at,"overlap-or-gap-in-original-carrier-range-partition")
        next_at=hi+1
    need(next_at==total,"original-carrier-range-total")


def load(raw,profile):
    need(0<len(raw)<=MAX_WIRE and b"\0" not in raw and not raw.startswith(b"\xef\xbb\xbf"),"annotation-jsonl-wire")
    rows=raw.split(b"\n")
    if rows[-1]==b"":
        rows.pop()
    need(len(rows)==profile.documents and all(0<len(row)<=131_072 and row.strip() for row in rows),
         "author-document-denominator-or-jsonl-line")
    docs=tuple(document(parse_both(line),profile) for line in rows)
    keys={d.name for d in docs}
    need(len(keys)==len(docs),"duplicate-author-document-identity")
    need(len({d.spelling for d in docs})==1,"mixed-layout-offset-key-spelling")
    need(sum(len(d.questions) for d in docs)==profile.questions,"author-question-denominator")
    partition((d.pages for d in docs),profile.page_inventory)
    partition((d.layouts for d in docs),profile.layout_inventory)
    return docs


def flags(a,b,pair,clean):
    # pair reports p and q at each granularity. The condition is exactly nonempty exclusive sides.
    pl,ql,pp,qp=pair
    layout=pl>=1 and ql>=1
    strong=pl>=2 and ql>=2
    good=clean and not (a.coordinate_warnings or b.coordinate_warnings or
                        a.cross_granularity_disagreements or b.cross_granularity_disagreements)
    return {"layout":layout,"strong_layout":strong,
            "page":pp>=1 and qp>=1,"strong_page":pp>=2 and qp>=2,
            "text_hint_layout":layout and a.mode==b.mode=="text",
            "text_hint_strong_layout":strong and a.mode==b.mode=="text",
            "text_possible_layout":layout and "nontext" not in (a.mode,b.mode),
            "text_possible_strong_layout":strong and "nontext" not in (a.mode,b.mode),
            "layout_without_conflicting_question_variants_or_coordinate_warnings":layout and good,
            "strong_layout_without_conflicting_question_variants_or_coordinate_warnings":strong and good}


def conflicting(qs):
    variants={}
    for q in qs:
        variants.setdefault(q.wording,set()).add((q.pages,q.layouts))
    return {key for key,labels in variants.items() if len(labels)>1}


def set_census(docs):
    components={key:set() for key in COUNT_BITS}
    doc_counts=Counter()
    relation=Counter()
    for doc in docs:
        masks={key:False for key in COUNT_BITS}
        bad=conflicting(doc.questions)
        for a,b in combinations(doc.questions,2):
            if a.wording==b.wording:
                continue
            p,q=len(a.layouts-b.layouts),len(b.layouts-a.layouts)
            u,v=len(a.pages-b.pages),len(b.pages-a.pages)
            relation[(min(p,q,3),max(min(p,3),min(q,3)))]+=1
            row=flags(a,b,(p,q,u,v),a.wording not in bad and b.wording not in bad)
            for name,enabled in row.items():
                masks[name] |= enabled
        for name,enabled in masks.items():
            if enabled:
                doc_counts[name]+=1
                components[name].add(doc.component)
    return (dict(doc_counts),{x:len(y) for x,y in components.items()},dict(relation))


def bit_identities(rows):
    universe={}
    masks=[]
    for items in rows:
        codes=[universe.setdefault(x,len(universe)) for x in sorted(items)]
        masks.append(sum(1<<i for i in codes))
    return masks


def bit_census(docs):
    # Re-express every support as a bit vector and group anchored questions independently.
    support_docs=[]
    arity=Counter()
    for doc in docs:
        states=tuple(zip(bit_identities(q.layouts for q in doc.questions),
                         bit_identities(q.pages for q in doc.questions),strict=True))
        bad=set()
        by_word={}
        for i,q in enumerate(doc.questions):
            if by_word.setdefault(q.wording,states[i])!=states[i]:
                bad.add(q.wording)
        present=set()
        for i in range(len(states)):
            for j in range(i):
                x,y=doc.questions[i],doc.questions[j]
                if x.wording==y.wording:
                    continue
                a,b=states[i],states[j]
                d=(a[0]^b[0],a[1]^b[1])
                p,q=(a[0]&d[0]).bit_count(),(b[0]&d[0]).bit_count()
                u,v=(a[1]&d[1]).bit_count(),(b[1]&d[1]).bit_count()
                arity[tuple(sorted((min(3,p),min(3,q))))]+=1
                if min(u,v)>0:
                    present.add("page")
                if min(u,v)>1:
                    present.add("strong_page")
                if min(p,q)==0:
                    continue
                both_text=x.mode=="text" and y.mode=="text"
                could_be_text=x.mode!="nontext" and y.mode!="nontext"
                clear=not(x.wording in bad or y.wording in bad or x.coordinate_warnings or y.coordinate_warnings
                          or x.cross_granularity_disagreements or y.cross_granularity_disagreements)
                for name,ok in (("layout",True),("strong_layout",min(p,q)>1),
                                ("text_hint_layout",both_text),("text_hint_strong_layout",both_text and min(p,q)>1),
                                ("text_possible_layout",could_be_text),
                                ("text_possible_strong_layout",could_be_text and min(p,q)>1),
                                ("layout_without_conflicting_question_variants_or_coordinate_warnings",clear),
                                ("strong_layout_without_conflicting_question_variants_or_coordinate_warnings",
                                 clear and min(p,q)>1)):
                    if ok:
                        present.add(name)
        support_docs.append((doc.component,present))
    counts=Counter(flag for _,flags_ in support_docs for flag in flags_)
    components={name:len({key for key,known in support_docs if name in known}) for name in COUNT_BITS}
    return dict(counts),components,dict(arity)


def census(raw,profile=NATIVE):
    docs=load(raw,profile)
    first=set_census(docs)
    second=bit_census(docs)
    need(first==second,"independent-capacity-replay-mismatch")
    docs_count,components,relations=first
    questions=tuple(q for d in docs for q in d.questions)
    hint=Counter(q.mode for q in questions)
    published_counts={"document_rows":len(docs),"question_rows":len(questions),
        "page_label_entries":sum(q.page_label_rows for q in questions),
        "layout_label_entries":sum(q.layout_label_rows for q in questions),
        "questions_with_multiple_distinct_page_ids":sum(len(q.pages)>=2 for q in questions),
        "questions_with_multiple_distinct_layout_boxes":sum(len(q.layouts)>=2 for q in questions)}
    docs_n, strong_n=(components[x] for x in ("layout","strong_layout"))
    ordinary=docs_n>=profile.minimum_components
    strong=strong_n>=profile.minimum_strong_components
    return {"declared_census":published_counts,"document_identity_components_upper":len({d.component for d in docs}),
            "exclusive_pair_document_row_upper_by_track":{k:docs_count.get(k,0) for k in sorted(COUNT_BITS)},
            "exclusive_pair_document_component_upper_by_track":dict(sorted(components.items())),
            "aggregate_candidate_pair_arity_histogram_capped_at_3":{f"{p}x{q}":n for (p,q),n in sorted(relations.items())},
            "annotation_inventory_partitions_checked":{"page_carrier_rows":profile.page_inventory,
                                                       "layout_carrier_rows":profile.layout_inventory},
            "location_schema":{"layout_range_spelling":docs[0].spelling,
                 "question_counts_by_modality_hint":{"text":hint["text"],"nontext":hint["nontext"],"unknown":hint["unknown"]},
                 "questions_without_page_labels":sum(not q.pages for q in questions),
                 "questions_without_layout_labels":sum(not q.layouts for q in questions),
                 "exact_duplicate_page_labels":sum(q.page_label_rows-len(q.pages) for q in questions),
                 "exact_duplicate_layout_labels":sum(q.layout_label_rows-len(q.layouts) for q in questions),
                 "questions_with_coordinate_warnings":sum(q.coordinate_warnings>0 for q in questions),
                 "questions_with_page_layout_label_disagreement":sum(q.cross_granularity_disagreements>0 for q in questions),
                 "documents_with_conflicting_normalized_question_variants":sum(bool(conflicting(d.questions)) for d in docs)},
            "gates":{"ordinary_components_required":profile.minimum_components,
                     "strong_both_exclusive_at_least_two_components_required":profile.minimum_strong_components,
                     "optimistic_ordinary_floor_met":ordinary,"optimistic_strong_floor_met":strong,
                     "annotation_upper_bound_gate_met":ordinary and strong,
                     "final_eligible_components_verified":False},
            "second_parser_and_independent_bit_count_agree":True,
            "upstream_rights_and_historical_overlap_verified":False,"candidate_carrier_opened":False,
            "native_score_or_encoder_opened":False,"owner_only_projection":True}


def header(raw,expected_size,etag=GIT_BLOB,revision=REVISION):
    try:
        lines=raw.decode("ascii").replace("\r\n","\n").split("\n")
    except UnicodeError:
        raise Stop("transfer-header-ascii") from None
    while lines and lines[-1]=="":
        lines.pop()
    need(lines and HTTP_OK.fullmatch(lines[0]) is not None and all(lines[1:]),"exactly-one-200-publisher-response")
    selected={}
    bound=BOUND_HEADERS
    for line in lines[1:]:
        name,colon,value=line.partition(":")
        need(colon and HEADER_NAME.fullmatch(name) is not None,"publisher-header-syntax")
        name=name.lower()
        if name in bound:
            need(name not in selected,"duplicate-binding-publisher-header")
            selected[name]=value.strip()
    need(selected.get("content-length")==str(expected_size)
         and selected.get("etag")==f'"{etag}"'
         and selected.get("x-repo-commit")==revision and selected.get("content-type")=="text/plain; charset=utf-8"
         and ("content-encoding" not in selected or selected["content-encoding"]=="identity")
         and "location" not in selected and "transfer-encoding" not in selected,"pinned-publisher-content-headers")


def private_read(path,cap):
    need(path.is_absolute() and path.parent==path.parent.resolve(),"owner-canonical-input-path")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        info=os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode)==0o600 and info.st_uid==os.geteuid()
             and 0<info.st_size<=cap,"owner-file-mode-or-size")
        raw=stream.read(cap+1)
    need(0<len(raw)==info.st_size<=cap,"owner-stable-bounded-file")
    return raw


def read_body(path,raw_headers,body_bytes=BODY_BYTES,etag=GIT_BLOB):
    header(raw_headers,body_bytes,etag)
    data=private_read(path,min(MAX_WIRE,body_bytes))
    need(len(data)==body_bytes and git_blob(data)==etag,"exact-git-blob-and-length")
    return data


def stage(expected):
    raw=(ROOT/MANIFEST).read_bytes()
    need(PIN.fullmatch(expected) is not None and digest(raw)==expected,"exact-stage-manifest")
    seen={}
    for line in raw.decode("ascii").splitlines():
        wanted,name=line.split(maxsplit=1)
        path=ROOT/name
        need(name in ROSTER and name not in seen and PIN.fullmatch(wanted) is not None and path.is_file()
             and not path.is_symlink() and digest(path.read_bytes())==wanted,"stage-source-roster-or-digest")
        seen[name]=wanted
    need(seen.keys()==ROSTER,"exact-stage-source-set")
    return seen["PROSPECTIVE_ANNOTATION_E458.md"]


def output(path,package):
    need(path.is_absolute() and path.parent==path.parent.resolve(),"owner-canonical-output")
    raw=encode(package)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def run(args):
    protocol=stage(args.stage_sha256)
    raw_headers=private_read(args.transfer_headers,16_384)
    body=read_body(args.annotation,raw_headers)
    decision=census(body)
    package={"study":STUDY,"phase":"annotation_only_optimistic_bound","protocol_sha256":protocol,
             "stage_sha256":args.stage_sha256,"source_revision":REVISION,"source_object":ITEM,
             "source_git_blob_sha1":GIT_BLOB,"source_bytes":len(body),"source_sha256":digest(body),
             "declared_license_metadata":"Apache-2.0","carrier_transfer_authorized_by_this_receipt":False,
             "safe_aggregate_only":True,**decision}
    return output(args.output,package)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256",required=True)
    for name in ("annotation","transfer-headers","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    try:
        print(run(parser.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (ValueError,TypeError,KeyError,DecimalException,OSError,OverflowError,RecursionError):
        raise SystemExit("annotation-custody-or-schema-unavailable") from None


if __name__=="__main__":
    main()
