"""Reconcile and count the frozen TabFact author roster, without model inference."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha1,sha256
import importlib.util
import io
import json
from math import fsum,isfinite
from pathlib import Path
import re
from unicodedata import normalize

BASE=Path(__file__).resolve().parent
SOURCE=BASE/"author-data-private"
PRE=Path("/private/tmp/kam-dec01/tabfact_small_source")
LINK=re.compile(r"#(.*?);-*[0-9]+,-*[0-9]+#")
UNK=re.compile(r"#([^#]+);-1,-1#")
TEMPLATE="Use only the caption and table to decide whether the claim is entailed or refuted."
PROMPT_PREFIX=TEMPLATE+"\n\nCaption (JSON string):\n"
ROW_HEADER="\n\nTable (JSON arrays, first row is column headers):\n"
CLAIM_HEADER="\n\nClaim (JSON string):\n"
ORDERS=(("Entailed","Refuted"),("Refuted","Entailed"))


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def data(path):
    return read(SOURCE/path)


def encoded(v):
    return json.dumps(v,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def must(condition,error):
    if not condition:
        raise ValueError(error)


def restore_links(s):
    return " ".join(x.strip() for x in LINK.split(UNK.sub("[UNK]",s)) if x.strip())


def strict_csv(text):
    return list(csv.reader(io.StringIO(text,newline=""),delimiter="#",strict=True))


def state_csv(text):
    """Independent original CSV parser for the pinned delimiter and quote dialect."""
    rows,fields,buf=[],[],[]
    state="empty"
    i=0
    def close_cell():
        fields.append("".join(buf))
        buf.clear()
    while i<len(text):
        ch=text[i]
        i+=1
        if state=="quoted":
            if ch=='"':
                if i<len(text) and text[i]=='"':
                    buf.append('"')
                    i+=1
                else:
                    state="closed"
            else:
                buf.append(ch)
            continue
        if ch in "\r\n":
            if ch=="\r" and i<len(text) and text[i]=="\n":
                i+=1
            if fields or buf or state!="empty":
                close_cell()
            rows.append(list(fields))
            fields.clear()
            state="empty"
        elif ch=="#":
            close_cell()
            state="empty"
        elif state=="closed":
            raise ValueError("Unexpected bytes after quoted cell")
        elif state=="empty" and ch=='"':
            state="quoted"
        else:
            state="text"
            buf.append(ch)
    must(state!="quoted","Unclosed quoted cell")
    if fields or buf or state!="empty":
        close_cell()
        rows.append(fields)
    return rows


def render(grid,caption,claim,order):
    a,b=ORDERS[order]
    return (PROMPT_PREFIX+encoded(caption)+ROW_HEADER+"\n".join(encoded(r) for r in grid)
            +CLAIM_HEADER+encoded(claim)+f"\n\nA. {a}\nB. {b}\nAnswer with A or B.")


def reconstruct(prompt,order):
    a,b=ORDERS[order]
    suffix=f"\n\nA. {a}\nB. {b}\nAnswer with A or B."
    must(prompt.startswith(PROMPT_PREFIX) and prompt.endswith(suffix),"Prompt wrapper changed")
    payload=prompt[len(PROMPT_PREFIX):-len(suffix)]
    cap,rows=payload.split(ROW_HEADER)
    lines,claim=rows.split(CLAIM_HEADER)
    return [json.loads(row) for row in lines.split("\n")],json.loads(cap),json.loads(claim)


def semantic_score(views):
    must(len(views)==2 and set(v[0] for v in views)=={0,1},"Missing mirrored views")
    centered=[(a-b) if order==0 else (b-a) for order,a,b in views]
    must(all(isfinite(x) for x in centered),"Nonfinite pair")
    return fsum(centered)/2


def exact_accuracy(scores,labels):
    must(len(scores)==len(labels) and bool(labels),"Missing labels")
    return sum((s>0 and l==1) or (s<0 and l==0) for s,l in zip(scores,labels,strict=True))/len(labels)


def fixture():
    text='h1#h2#""\r\n"x# y"#"quote ""one"""#\r\n"two\r\nlines"#é# x \r\n##\r\n'
    expected=[["h1","h2",""],["x# y",'quote "one"',""],["two\r\nlines","é"," x "],["","",""]]
    assert strict_csv(text)==state_csv(text)==expected
    cap="frozen\narticle caption"
    claim='count the row with "x # y" and é'
    assert all(reconstruct(render(expected,cap,claim,o),o)==(expected,cap,claim) for o in (0,1))
    grouped=[[(0,6.,2.),(1,1.,4.)],[(0,4.,5.),(1,6.,2.)],[(0,1.,0.),(1,1.,0.)]]
    z=[semantic_score(v) for v in grouped]
    assert z==[3.5,-2.5,0.] and [semantic_score(v[::-1]) for v in grouped]==z
    assert exact_accuracy(z,[1,0,1])==2/3
    assert restore_links(" #long claim;0,1#  then #miss;-1,-1# . ")=="long claim then [UNK] ."
    return {"independent_csv_quoted_multiline_unicode_empty":True,"both_prompt_reconstructions":True,
            "score_invariant_to_view_sequence":True,"tie_is_incorrect":True,
            "author_link_decoding_fixture":True,"gpu_forwards":0}


def audit_source():
    route=read(BASE/"route-private.json")
    receipt=read(SOURCE/"verified-blobs-private.json")
    must(digest(BASE/"PROTOCOL.md")==route["protocol_sha256"] and
         digest(BASE/"route-private.json")==receipt["route_sha256"],"Protocol or source route differs")
    for k,proof in receipt["files"].items():
        r=(SOURCE/k).read_bytes()
        must(sha256(r).hexdigest()==proof["sha256"] and len(r)==proof["bytes"] and
             sha1(f"blob {len(r)}\0".encode()+r).hexdigest()==route["files"][k]["git_blob"],
             "Official source file hash differs")
    must(set(route["files"])==set(receipt["files"]) and len(receipt["files"])==305,"Unexpected author file inventory")
    for name,sha in route["installed_metadata_sha256"].items():
        must(digest(PRE/"metadata"/name)==sha,"Prior metadata differs")
    for name,sha in route["official_new_code_sha256"].items():
        must(digest(BASE/"metadata"/name)==sha,"Official code differs")
    must(digest(BASE/"metadata"/"tree.json")==route["tree_metadata_sha256"],"Metadata tree differs")
    return route,receipt


def native_roster(small):
    r1=data("collected_data/r1_training_all.json")
    r2=data("collected_data/r2_training_all.json")
    full=data("tokenized_data/full_cleaned.json")
    matches={}; raw_total=equals_filtered=0
    names=set(small)
    lexical=[]
    overlap=len(names&set(r1)&set(r2))
    for t,entry in full.items():
        if t not in names:
            continue
        must(t in r1 or t in r2,"No canonical raw claims")
        block=r1[t] if t in r1 else r2[t]
        must(len(block)==3 and len(entry)==4,"Unexpected author raw/tokenized schema")
        claim_list,lab,cap=block
        token_claims,tl,tags,tc=entry
        must(len(claim_list)==len(lab) and len(token_claims)==len(tl)==len(tags),"Source rows differ in length")
        retained=[(i,claim,label) for i,(claim,label) in enumerate(zip(claim_list,lab,strict=True)) if "=" not in claim]
        raw_total+=len(claim_list)
        equals_filtered+=len(claim_list)-len(retained)
        must(len(retained)==len(token_claims),"Raw filter fails tokenized row count")
        must([l for _,_,l in retained]==tl and cap==tc,"Native raw and tokenized author polarity/caption disagree")
        must(all(type(x) is int and x in (0,1) for x in tl),"Labels must be author binary integers")
        for (ordinal,claim,label),linked in zip(retained,token_claims,strict=True):
            lexical.append((t,restore_links(linked),label,ordinal,claim))
        matches[t]=cap
    must(set(matches)==names,"Official tokenized/native roster loses a registered table")
    return matches,lexical,{"raw_claims":raw_total,"equals_skipped":equals_filtered,"raw_table_id_round_collisions":overlap}


def official_tsv(small):
    f=SOURCE/"processed_datasets/tsv_data_horizontal/small_test.tsv"
    with f.open("r",encoding="utf-8") as stream:
        rows=list(csv.reader(stream,delimiter="\t",quotechar=None))
    must(all(len(x)==6 and x[0] in set(small) and x[5] in ("0","1") for x in rows),
         "Author TSV contains a header, malformed row or unregistered table")
    all_rows=[(x[0],x[4],int(x[5])) for x in rows]
    metadata=(f.parent/"meta.json").read_text()
    decoder=json.JSONDecoder()
    versions=[]
    while metadata.strip():
        metadata=metadata.lstrip()
        entry,end=decoder.raw_decode(metadata)
        must(isinstance(entry,dict),"Malformed append-only author metadata")
        versions.append(entry.get("small_test_total"))
        metadata=metadata[end:]
    must(versions and versions[-1]==len(rows),"Latest author metadata total differs from published TSV")
    scored=all_rows[1:]
    must({r[0] for r in scored}=={r[0] for r in all_rows}==set(small),
         "Author first-row skip loses a registered table")
    return all_rows,scored,versions


def article_components(small,tree,grids):
    src=PRE/"metadata"
    pm=read(src/"table_to_page.json")
    spec=importlib.util.spec_from_file_location("old_metadata_audit",PRE/"metadata_audit.py")
    checker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    def keys(s):
        return {t:checker.article_key(pm[t]) for t in s if t in pm}
    train,val=(read(src/f"{n}_id.json") for n in ("train","val"))
    test=read(src/"test_id.json")
    must(len(set(small))==298 and set(small)<=set(test) and not (set(small)&(set(train)|set(val))),
         "Author standard table-ID splits overlap or omit small roster")
    articles=keys(small)
    kt,kv=(set(keys(i).values()) for i in (train,val))
    known=set(articles.values())
    sids=known&(kt|kv)
    must((len(known&kt),len(known&kv),len(sids),len(small)-len(articles))==(135,54,143,17),
         "Article metadata counts differ from E145")
    aliases=defaultdict(list)
    for t in small:
        if t in articles:
            aliases[("page",articles[t])].append(t)
        grid=[[normalize("NFC",c) for c in r] for r in grids[t]]
        aliases[("table",encoded(grid))].append(t)
    leader={t:t for t in small}
    def find(x):
        while leader[x]!=x:
            x=leader[x]
        return x
    for _,seq in aliases.items():
        for v in seq[1:]:
            u0,u1=sorted((find(seq[0]),find(v)))
            leader[u1]=u0
    groups={t:find(t) for t in small}
    def gid(t):
        k=f"data/all_csv/{t}"
        return tree[k]["sha"] if k in tree else None
    def cross(rows):
        refs={gid(t) for t in rows}
        return sum(gid(t) in refs for t in small)
    counts=Counter(groups.values())
    return groups,{"known_publisher_article_crossing":len(sids),"article_key_missing":len(small)-len(articles),
       "tables_on_crossing_article":sum(t in articles and articles[t] in sids for t in small),
       "exact_table_git_blob_crossings_train":cross(train),"exact_table_git_blob_crossings_validation":cross(val),
       "exact_table_nfc_grid_duplicate_groups":sum(k[0]=="table" and len(v)>1 for k,v in aliases.items()),
       "analysis_components":len(counts),"analysis_component_size_distribution":dict(Counter(counts.values()))}


def measure(args,fixture_result):
    route,source=audit_source()
    small=read(PRE/"metadata"/"small_test_id.json")
    captions,native,native_counts=native_roster(small)
    official,legacy,metadata_versions=official_tsv(small)
    exact=[(t,claim,label) for t,claim,label,_,_ in native]
    must(exact==official,"Native ordinal/label alignment does not reproduce the author TSV row sequence")
    must(exact[1:]==legacy,"Historical first-row interpretation differs")
    simple,complex_=(set(data(f"data/{name}_test_id.json")) for name in ("simple","complex"))
    must(not (simple&complex_) and set(small)<=(simple|complex_),"Author simple/complex strata overlap or omit tables")
    grids={}
    shape=Counter()
    for t in small:
        p=SOURCE/f"data/all_csv/{t}"
        text=p.read_bytes().decode("utf-8")
        cells=strict_csv(text)
        must(cells==state_csv(text) and bool(cells) and bool(cells[0]),"Original table cell parser disagrees")
        must(all(row for row in cells),"Empty CSV record makes independent table geometry ambiguous")
        grids[t]=cells
        if any(len(row)!=len(cells[0]) for row in cells):
            shape["ragged_tables"]+=1
        if len(set(cells[0]))!=len(cells[0]):
            shape["duplicated_header_tables"]+=1
        shape["source_rows_including_headers"]+=len(cells)
        shape["source_cells"]+=sum(map(len,cells))
        shape["empty_cells"]+=sum(c=="" for row in cells for c in row)
    t={x["path"]:x for x in read(BASE/"metadata"/"tree.json")["tree"]}
    groups,component_counts=article_components(small,t,grids)
    raw_same=Counter((table,claim) for table,_,_,_,claim in native)
    def canonical(x):
        return " ".join(normalize("NFKC",x).casefold().split())
    norm_same=defaultdict(list)
    for table,_,label,_,claim in native:
        norm_same[table,canonical(claim)].append(label)
    duplicates={"extra_same_table_verbatim_rows":sum(n-1 for n in raw_same.values()),
       "extra_same_table_normalized_rows":sum(len(s)-1 for s in norm_same.values()),
       "same_table_normalized_duplicate_conflicting_labels":sum(len(set(s))>1 for s in norm_same.values())}
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    letters=[tok(x,add_special_tokens=False)["input_ids"] for x in ("A","B")]
    must(all(len(a)==1 for a in letters) and letters[0]!=letters[1],"Continuation letters not distinct single tokens")
    widths=[[],[]]
    prompt_token_hash=sha256()
    soft_prep=[]
    for i,(table,_,label,ordinal,claim) in enumerate(native):
        row={"table":table,"ordinal":ordinal,"official_legacy":bool(i),"cap":captions[table],
             "claim":claim,"label":label,"group":groups[table]}
        soft_prep.append(row)
        for order in range(2):
            prompt=render(grids[table],captions[table],claim,order)
            must(reconstruct(prompt,order)==(grids[table],captions[table],claim),
                 "Native table fields or claim not preserved")
            wrapped=tok.apply_chat_template([{"role":"user","content":prompt}],
                         tokenize=False,add_generation_prompt=True)
            seq=tok(wrapped,add_special_tokens=False)["input_ids"]
            widths[order].append(len(seq))
            prompt_token_hash.update(encoded(seq).encode()+b"\0")
    clipped=sum(a>4096 or b>4096 for a,b in zip(*widths,strict=True))
    labels=lambda r:dict(Counter(x[2] for x in r))
    strata=lambda r:dict(Counter("simple" if x[0] in simple else "complex" for x in r))
    short={"author_release":route["commit"],"official_author_tsv_rows":len(official),"historical_scored_rows":len(legacy),
           "append_only_author_metadata_small_totals":metadata_versions,
           "one_headerless_first_row_omission":True,"all_298_tables_present_in_both":True,"native_filter":native_counts,
           "author_full_label_counts":labels(official),"author_legacy_label_counts":labels(legacy),
           "author_full_claim_strata":strata(official),"author_legacy_claim_strata":strata(legacy),
           "duplicates":duplicates,"components":component_counts,"table_geometry":dict(shape),
           "whole_render_reconstructions":2*len(native),"sequence_lengths_minmax":[[min(w),max(w)] for w in widths],
           "paired_width_changes":sum(a!=b for a,b in zip(*widths,strict=True)),
           "over_4096_in_either_order":clipped,"continuation_token_ids":[x[0] for x in letters],
           "ordered_prompt_token_commitment":prompt_token_hash.hexdigest(),
           "tokenizer_pins":{n:digest(args.tokenizer/n) for n in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json")},
           "official_source_downloads":source["downloaded_count"],"official_source_downloaded_bytes":source["source_byte_count"],
           "author_hidden_test_files_opened":0,"gpu_forwards":0,"model_scores":0,"generated_fixture":fixture_result}
    if args.private is not None and clipped==0:
        args.private.mkdir(mode=0o700)
        def write_private(name,value):
            with (args.private/name).open("x") as f:
                json.dump(value,f,sort_keys=True,ensure_ascii=False,separators=(",",":"));f.write("\n")
        tables={sha256(k.encode()).hexdigest():{"grid":grid,"caption":captions[k]} for k,grid in grids.items()}
        examples={}; gold={}
        for x in soft_prep:
            hid=sha256(x["table"].encode()).hexdigest()
            rid=sha256(f"{hid}\0{x['ordinal']}".encode()).hexdigest()
            examples[rid]={"table":hid,"claim":x["claim"]}
            gold[rid]={"label":x["label"],"legacy_row":x["official_legacy"],
                       "component":sha256(x["group"].encode()).hexdigest()}
        write_private("tables.json",tables)
        write_private("claims.json",examples)
        write_private("gold.json",gold)
        short["private_locks"]={n:digest(args.private/n) for n in ("tables.json","claims.json","gold.json")}
    short["whole_source_feasible"]=clipped==0
    return short


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--private",type=Path)
    args=p.parse_args()
    f=fixture()
    info=measure(args,f) if args.tokenizer else f
    with args.output.open("x") as out:
        json.dump(info,out,sort_keys=True,indent=2);out.write("\n")
    if args.tokenizer:
        print("Matched official row and polarity replay. Whole-table width gate:",info["whole_source_feasible"],flush=True)


if __name__=="__main__":
    main()
