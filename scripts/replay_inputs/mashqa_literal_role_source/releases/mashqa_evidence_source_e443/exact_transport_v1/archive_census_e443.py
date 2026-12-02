"""Header-authenticated capacity from a publisher-linked ZIP, producing no native records."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from acquire_e443 import PIN, SIZE, need, json_raw, raw_write

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from count_mashqa_e443 import PUBLISHED, Document, Question, graph, normalized_article, parse_role, select_pair, spans

MD5 = "f123af952e2a78d3ab092c4b3a6038a0"
ROLE_FILES = {role: f"{suffix}_webmd_squad_v2_consec.json" for role,suffix in
              (("train","train"),("development","val"),("test","test"))}
SAFE_METADATA_KEYS = frozenset(("url","article_url","source_url","article_id","doc_id","document_id","title","id"))
PICKED = {0:{"data":1}, 2:{"paragraphs":3}, 4:{"context":None,"qas":5,"sent_starts":None},
          6:{"id":None,"question":None}}
OPAQUE = re.compile(r'"(?:[^"\\]|\\.)*"|[^"\[\]{}]+|[\[\]{}]',re.DOTALL)
WS = re.compile(r'[ \t\r\n]*')
DECODE = json.JSONDecoder()


def authenticated_zip(path):
    meta=path.stat()
    need(stat.S_ISREG(meta.st_mode) and not path.is_symlink() and meta.st_mode&0o077==0 and meta.st_size==SIZE,
         "archive_not_exact_owner_only_regular_file")
    with path.open("rb") as source:
        need(file_digest(source,"sha256").hexdigest()==PIN,"publisher_sha256_changed")
        source.seek(0)
        need(file_digest(source,"md5").hexdigest()==MD5,"publisher_md5_changed")
    return ZipFile(path)


def validate_members(archive):
    items=archive.infolist()
    names=set()
    role_items={}
    terms=0
    unknown=Counter()
    packed=decoded=0
    for item in items:
        path=PurePosixPath(item.filename)
        bits=item.filename.rstrip("/").split("/")
        need(not path.is_absolute() and all(b not in ("", ".", "..") for b in bits)
             and "\\" not in item.filename and ":" not in item.filename and "\x00" not in item.orig_filename,
             "invalid_archive_member_path")
        canonical="/".join(bits).casefold()
        need(canonical not in names,"duplicate_or_case_ambiguous_member")
        names.add(canonical)
        mode=(item.external_attr>>16)&0xFFFF
        kind=stat.S_IFMT(mode)
        need(kind in (0,stat.S_IFDIR if item.is_dir() else stat.S_IFREG),"nonregular_archive_member")
        need(not (item.flag_bits&1) and item.compress_type in (ZIP_STORED,ZIP_DEFLATED),"unsupported_zip_representation")
        need(path.suffix.casefold() not in (".exe",".py",".pyd",".js",".so",".sh",".dylib",".jar",".zip",".gz",".tar"),
             "inner_executable_or_archive")
        packed+=item.compress_size
        decoded+=item.file_size
        if item.is_dir():
            continue
        for role,basename in ROLE_FILES.items():
            if path.name==basename:
                need(role not in role_items,"duplicate_role_basename")
                role_items[role]=item
                break
        else:
            terms+=path.name.casefold() in ("readme","readme.txt","readme.md","license","license.txt","copying","terms")
            kind="json" if path.suffix.lower()==".json" else "ds_store" if path.name==".DS_Store" else "other"
            unknown[kind]+=1
    need(0<packed<=64*1024**2 and 0<decoded<=384*1024**2,"aggregate_archive_overrun")
    need(set(role_items)==set(ROLE_FILES),"missing_hypothesized_role_basename")
    result={"study":"kam-e443-authenticated-zip-header-v1","archive_sha256":PIN,"archive_md5":MD5,
            "compressed_file_bytes":SIZE,"member_count":len(items),"directory_count":sum(item.is_dir() for item in items),
            "packed_member_bytes":packed,"decoded_member_bytes":decoded,
            "matching_role_member_bytes":{role:item.file_size for role,item in role_items.items()},
            "known_basenames":ROLE_FILES,"author_documented_role_basenames":["train","development"],
            "test_name_by_release_only":True,"unopened_auxiliary_file_types":dict(unknown),
            "obvious_terms_member_name_matches":terms,"member_bodies_opened_in_phase":0}
    return role_items,result


def skip_undecoded(source,index):
    """Skip an unobserved value structurally; no descendant token value is decoded."""
    root=source[index]
    if root not in "[{":
        token=OPAQUE.match(source,index)
        need(token is not None,"invalid_skipped_value")
        if root=='"':
            return token.end()
        end=index
        while end<len(source) and source[end] not in ",]} \t\r\n":
            end+=1
        need(end>index,"empty_skipped_scalar")
        return end
    stack=[]
    for token in OPAQUE.finditer(source,index):
        start=source[token.start()]
        if start in "[{":
            stack.append(start)
            need(len(stack)<=64,"nested_value_overrun")
        elif start in "]}":
            need(stack and (stack.pop(),start) in (("[","]"),("{","}")),"unbalanced_skipped_value")
            if not stack:
                return token.end()
    raise ValueError("unclosed_skipped_value")


def decode_test_source(source):
    metadata=Counter()

    def project(index,level):
        index=WS.match(source,index).end()
        if level is None:
            return DECODE.raw_decode(source,index)
        if level in (1,3,5):
            need(source[index]=="[","expected_source_array")
            index=WS.match(source,index+1).end()
            items=[]
            while source[index]!="]":
                item,index=project(index,level+1)
                items.append(item)
                index=WS.match(source,index).end()
                if source[index]=="]":
                    break
                need(source[index]==",","expected_source_array_delimiter")
                index=WS.match(source,index+1).end()
            return items,index+1
        need(source[index]=="{","expected_source_object")
        index=WS.match(source,index+1).end()
        fields={}
        seen=set()
        options=PICKED[level]
        while source[index]!="}":
            key,index=DECODE.raw_decode(source,index)
            need(type(key) is str and key not in seen,"malformed_or_repeated_source_field")
            seen.add(key)
            index=WS.match(source,index).end()
            need(source[index]==":","expected_source_member_delimiter")
            index=WS.match(source,index+1).end()
            if level in (2,4) and key in SAFE_METADATA_KEYS:
                metadata[f"level_{level}_{key}"]+=1
            if key in options:
                fields[key],index=project(index,options[key])
            else:
                index=skip_undecoded(source,index)
            index=WS.match(source,index).end()
            if source[index]=="}":
                break
            need(source[index]==",","expected_source_object_delimiter")
            index=WS.match(source,index+1).end()
        return fields,index+1

    payload,end=project(0,0)
    need(WS.match(source,end).end()==len(source),"trailing_source_bytes")
    return payload,metadata


def test_docs(payload):
    need(type(payload.get("data")) is list,"test_source_root_schema")
    docs=[]
    for i,entry in enumerate(payload["data"]):
        need(type(entry.get("paragraphs")) is list and entry["paragraphs"],"test_source_entry_schema")
        for paragraph in entry["paragraphs"]:
            context=paragraph.get("context")
            need(type(context) is str and bool(context.strip()) and type(paragraph.get("qas")) is list,
                 "test_source_paragraph_schema")
            try:
                coords=spans(paragraph.get("sent_starts"),len(context),ordered=True)
                sentence=tuple(context[lo:lo+n] for lo,n in coords)
                if not all(s.strip() for s in sentence):
                    coords,sentence=None,()
            except ValueError:
                coords,sentence=None,()
            questions=[]
            for row in paragraph["qas"]:
                qid=row.get("id")
                q=row.get("question")
                need(type(qid) in (int,str) and (type(qid) is int or qid.strip()) and type(q) is str and q.strip(),
                     "test_source_question_schema")
                questions.append(Question((type(qid).__name__,qid),normalized_article(q),None,"test_gold_sealed",None))
            docs.append(Document("test",i,None,context,coords,sentence,tuple(questions)))
    return docs


def census(archive,role_items):
    docs=[]
    by_role={}
    for role,item in role_items.items():
        with archive.open(item) as member:
            raw=member.read(item.file_size+1)
        need(len(raw)==item.file_size,"invalid_role_member_length")
        if role=="test":
            payload,meta=decode_test_source(raw.decode("utf-8"))
            current=test_docs(payload)
        else:
            payload=json.loads(raw)
            current=parse_role(role,payload,{})
            meta=Counter()
            for entry in payload["data"]:
                meta.update(f"level_2_{key}" for key in SAFE_METADATA_KEYS.intersection(entry))
                for paragraph in entry["paragraphs"]:
                    meta.update(f"level_4_{key}" for key in SAFE_METADATA_KEYS.intersection(paragraph))
        del raw,payload
        statuses=Counter(q.status for d in current for q in d.q)
        total=sum(statuses.values())
        by_role[role]={"entries":len({d.entry for d in current}),"contexts":len(current),"questions":total,
                       "published_questions":PUBLISHED[role],"publisher_question_count_matches":total==PUBLISHED[role],
                       "invalid_sentence_inventories":sum(d.coordinates is None for d in current),
                       "known_article_like_schema_field_counts":dict(meta),"candidate_coordinate_label_status_counts":dict(statuses),
                       "answer_mapped_text_agreement_counts":dict(Counter(q.literal for d in current for q in d.q if q.literal))}
        docs.extend(current)
    result={"study":"kam-e443-archive-exploratory-census-v1","archive_sha256":PIN,"roles":by_role,
            "native_test_answer_values_decoded":0,"test_strict_twin_count":None,"confirmatory_article_gate":"closed",
            "canonical_article_bindings_proven":0,"prior_component_ledger_coverage_complete":False,
            "native_rows_ids_exported":0,"models_scored":0}
    if not all(item["publisher_question_count_matches"] for item in by_role.values()):
        result["graph_status"]="stopped_original_published_role_count_mismatch"
        return result
    try:
        components,near=graph(docs)
    except ValueError as err:
        need(str(err)=="strict_near_duplicate_exact_comparison_budget","unexpected_context_graph_validation_failure")
        result["graph_status"]="stopped_exact_comparison_budget"
        return result
    groups=defaultdict(list)
    for i,document in enumerate(docs):
        groups[components.find(i)].append(document)
    for role,counts in by_role.items():
        counts["contexts_and_questions_component_count"]=0
        counts["contexts_and_questions_cross_role_component_count"]=0
        if role!="test":
            counts["strict_context_twins_per_single_role_component"]=0
            counts["strict_context_twin_options"]=0
    for group in groups.values():
        roles={doc.role for doc in group}
        for role in roles:
            counts=by_role[role]
            counts["contexts_and_questions_component_count"]+=1
            counts["contexts_and_questions_cross_role_component_count"]+=int(len(roles)>1)
        mapping=defaultdict(list)
        for doc in group:
            if doc.role!="test" and doc.coordinates is not None:
                mapping[(doc.role,doc.context,doc.coordinates,doc.sentences)].extend(doc.q)
        selected=set()
        for (role,context,coordinates,sentences),questions in mapping.items():
            best,measures=select_pair(role,context,coordinates,sentences,questions)
            by_role[role]["strict_context_twin_options"]+=measures["strict_pairs"]
            if best is not None:
                selected.add(role)
        if len(roles)==1:
            for role in selected:
                by_role[role]["strict_context_twins_per_single_role_component"]+=1
    result.update(graph_status="completed_exploratory_only",graph_total_components=len(groups),near_duplicate_matches=near)
    return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--header-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(mode=0o700)
    try:
        with authenticated_zip(args.archive) as archive:
            role_items,header=validate_members(archive)
            raw_write(args.output/"archive-header.safe.json",json_raw(header))
            if args.header_only:
                return
            answer=census(archive,role_items)
        raw_write(args.output/"census.safe.json",json_raw(answer))
    except Exception as err:
        raw_write(args.output/"stop.safe.json",json_raw({"status":"source-audit-stop","exception_family":type(err).__name__}))
        raise SystemExit("Source audit stopped; see safe status receipt.") from None


if __name__=="__main__":
    main()
