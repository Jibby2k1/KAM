"""Qualify matched GPO bill versions using official day and byte fixity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from itertools import combinations
from pathlib import Path
import json
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from metadata import CONGRESSES, sha

HERE=Path(__file__).resolve().parent
ELEMENTS={"title","subtitle","chapter","division","part","subpart","section"}
QUOTE={"quoted-block","quoted-inline"}
USD=re.compile(r"(?<![\w$])\$(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{2})?(?![\d,]|\.[0-9])")
SCALE=re.compile(r"^\s+(?:thousand|million|billion|trillion)\b", re.I)
WORDS=re.compile(r"\w+")


class Excluded(ValueError):
    pass


def name(node):
    return node.tag.rsplit("}",1)[-1]


def clean(text):
    return " ".join(unicodedata.normalize("NFKC",text).split())


def children(node,label):
    return [x for x in node if name(x)==label]


def immediate(node,label):
    got=children(node,label)
    return "".join(got[0].itertext()) if len(got)==1 else ""


def one(node,label):
    got=[clean("".join(n.itertext())) for n in node.iter() if name(n)==label]
    if len(got)!=1 or not got[0]:
        raise Excluded("missing_or_duplicate_metadata")
    return got[0]


def publication(mods,edition):
    links={clean("".join(e.itertext())) for e in mods.iter() if name(e) in {"identifier","recordIdentifier","url"}}
    if not any(edition in x for x in links):
        raise Excluded("mods_package_mismatch")
    label=one(mods,"dateIssued")
    if not re.fullmatch(r"\d{4}-\d\d-\d\d",label):
        raise Excluded("ambiguous_publication_day")
    return date.fromisoformat(label)


def match_fixity(root,edition,content):
    candidates=[]
    for obj in root:
        if name(obj)!="object":
            continue
        if any(name(p)=="originalName" and (p.text or "").strip()==edition+".xml" for p in obj.iter()):
            candidates.append(obj)
    if len(candidates)!=1:
        raise Excluded("missing_unique_premis_xml_object")
    algorithm=one(candidates[0],"messageDigestAlgorithm")
    if algorithm.lower().replace("-","")!="sha256" or one(candidates[0],"messageDigest").lower()!=sha(content):
        raise Excluded("premis_sha256_mismatch")


def walk_sections(node,path=(),quoted=False):
    tag=name(node)
    quoted=quoted or tag in QUOTE
    if quoted:
        return
    enum=clean(immediate(node,"enum"))
    if tag in ELEMENTS and enum:
        path=(*path,(tag,enum.casefold()))
    if tag=="section" and not any(name(x)=="section" for x in list(node.iter())[1:]):
        heading=clean(immediate(node,"header")).casefold()
        body=clean(" ".join("".join(e.itertext()) for e in node if name(e) not in {"enum","header"}))
        if enum and heading:
            yield path,heading,body
    for child in node:
        yield from walk_sections(child,path,quoted)


def second_sections(path):
    args=["xsltproc","--nonet",str(HERE/"sections.xsl"),str(path)]
    raw=subprocess.run(args,capture_output=True,check=True).stdout
    doc=ET.fromstring(raw)
    items=[]
    for row in doc.findall("item"):
        enum=clean(row.findtext("enum") or "")
        heading=clean(row.findtext("heading") or "").casefold()
        if enum and heading:
            fields=[]
            for e in row.findall("path/step"):
                label,value=(e.text or "").split("|",1)
                fields.append((label,clean(value).casefold()))
            body=clean(" ".join(s.text or "" for s in row.findall("body/fragment")))
            items.append((tuple(fields),heading,body))
    return items


def extract_amount(body):
    if body.count("$")!=1:
        return None
    values=list(USD.finditer(body))
    if len(values)!=1 or SCALE.match(body[values[0].end():]):
        return None
    return int(100*Decimal(values[0].group()[1:].replace(",","")))


def sheet(path):
    try:
        tree=ET.parse(path).getroot()
        first=list(walk_sections(tree))
        second=second_sections(path)
    except (ET.ParseError, subprocess.CalledProcessError) as err:
        raise Excluded("section_xml_parser_error") from err
    if first!=second:
        raise Excluded("section_extractors_disagree")
    used=Counter((p,h) for p,h,_ in first)
    entries={}
    for p,h,body in first:
        a=extract_amount(body)
        if used[p,h]==1 and a is not None:
            entries[p,h]=(a,body)
    return entries


def editions(root,eid,files):
    result={}
    for kind in ("mods","premis","text"):
        key=(eid,kind)
        if key not in files:
            raise Excluded("unavailable_three_form_package")
        source=root/eid/(kind+".xml")
        raw=source.read_bytes()
        assert sha(raw)==files[key]["sha256"] and len(raw)==files[key]["bytes"]
        result[kind]=raw
    try:
        day=publication(ET.fromstring(result["mods"]),eid)
        match_fixity(ET.fromstring(result["premis"]),eid,result["text"])
    except ET.ParseError as err:
        raise Excluded("metadata_xml_parser_error") from err
    return day,sheet(root/eid/"text.xml")


def tokens(text):
    return WORDS.findall(USD.sub(" monetary-value ",text.casefold()))


def fingerprint(row):
    # Selection keeps the oldest authoritative text with its amount suppressed.
    lex=tokens(row["old_body"])
    if len(lex)<5:
        return {tuple(lex)}
    return set(zip(lex,lex[1:],lex[2:],lex[3:],lex[4:]))


def independent_pairs(entries):
    unit={i:i for i in range(len(entries))}
    def find(i):
        while unit[i]!=i:
            i=unit[i]
        return i
    prepared=[fingerprint(v) for v in entries]
    for i,j in combinations(range(len(entries)),2):
        a,b=prepared[i],prepared[j]
        old,other=entries[i],entries[j]
        if 10*len(a&b)>=9*len(a|b) or (old["anchor"]==other["anchor"] and old["old_body"]==other["old_body"]):
            left,right=sorted((find(i),find(j)))
            unit[right]=left
    groups=defaultdict(list)
    for i,e in enumerate(entries):
        groups[find(i)].append(e)
    kept=[group[0] for group in groups.values() if len(group)==1]
    by={}
    for block in CONGRESSES:
        choices=[v for v in kept if int(v["block"])==block]
        groups_fixed=defaultdict(list)
        for e in choices:
            magnitude=len(str(e["old_amount"]//100))
            groups_fixed[magnitude].append(e["old_amount"]!=e["new_amount"])
        exact=sum(min(sum(flags),len(flags)-sum(flags)) for flags in groups_fixed.values())
        by[str(block)]={"independent_eligible":len(choices),"changed":sum(e["old_amount"]!=e["new_amount"] for e in choices),
                        "stable":sum(e["old_amount"]==e["new_amount"] for e in choices),"matched_change_stable_pairs":exact}
    return by,len(entries)-len(kept)


def qualify(index,body,out):
    plan_path=index/"private-plan.json"
    meta=json.loads((index/"metadata-receipt.json").read_bytes())
    assert sha(plan_path.read_bytes())==meta["selection_sha256"]
    plan=json.loads(plan_path.read_bytes())
    refs=body/"private-receipt.json"
    inventory=json.loads(refs.read_bytes())
    files={(v["edition"],v["kind"]):v for v in inventory if "sha256" in v}
    assert len(inventory)==288
    outputs=[]
    totals={}
    for block,rows in plan.items():
        reasons=Counter()
        for p in rows:
            early=p["versions"]["ih"]["name"][:-4]
            later=p["versions"]["rh"]["name"][:-4]
            try:
                old,x=editions(body,early,files)
                new,y=editions(body,later,files)
                if old>=new:
                    raise Excluded("missing_strict_day_order")
                common=sorted(x.keys()&y.keys())
                if not common:
                    raise Excluded("no_shared_unique_dollar_section")
            except Excluded as err:
                reasons[str(err)]+=1
                continue
            anchor=common[0]
            outputs.append({"block":block,"anchor":anchor,"old_body":x[anchor][1],
                            "old_amount":x[anchor][0],"new_amount":y[anchor][0]})
            reasons["matched_leaf_section"]+=1
        totals[block]=dict(reasons)
    matching,duplicated=independent_pairs(outputs)
    gate=sum(v["matched_change_stable_pairs"]>0 for v in matching.values())>=3
    report={"known_source_plan_sha256":sha(plan_path.read_bytes()),"protocol_sha256":sha((HERE/"PROTOCOL.md").read_bytes()),
            "file_receipt_sha256":sha(refs.read_bytes()),"file_requests":len(inventory),"files_received":len(files),
            "bytes":sum(v["bytes"] for v in files.values()),"qualification":totals,"match":matching,
            "excluded_non_singleton_components":duplicated,"passed":gate,"model_run":False}
    with out.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print(report,flush=True)


def fixture():
    for text,value in (("appropriates $20,000.",2000000),("$5.20 complete",520),("$6 billion",None),
                       ("$10 and $20",None),("no amount",None),("$5,00",None)):
        assert extract_amount(text)==value
    sample=HERE/"illustration-chamber.xml"
    m=ET.parse(HERE/"illustration-mods.xml").getroot()
    p=ET.parse(HERE/"illustration-premis.xml").getroot()
    match_fixity(p,"BILLS-116hr1010rh",sample.read_bytes())
    assert publication(m,"BILLS-116hr1010rh")==date(2019,5,10)
    assert list(walk_sections(ET.parse(sample).getroot()))==second_sections(sample)
    print("Verified currency parser, older illustrative MODS issue day, byte-equal PREMIS hash, and independent XML extraction.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    for item in ("index","capture","out"):
        p.add_argument(f"--{item}",type=Path)
    a=p.parse_args()
    if a.fixture:
        fixture()
    else:
        qualify(a.index,a.capture,a.out)
