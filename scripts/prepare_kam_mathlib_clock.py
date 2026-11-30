#!/usr/bin/env python3
"""Build an independently pinned, real-release Mathlib clock fixture."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tarfile import open as tar_open
import re

tops={'Algebra','Analysis','CategoryTheory','Data','Geometry','MeasureTheory','NumberTheory','Order','Probability','Topology','RingTheory','LinearAlgebra'}
start=re.compile(r'(?m)^(?:[ \t]*@\[[^\n]*?\][ \t]+)?(?:protected[ \t]+)?(?:theorem|lemma)[ \t]+([a-zA-Z_][a-zA-Z_0-9\'.]*)(?=\s|:)')
noise=re.compile(r'/\-|\-/|--|"')
strings=re.compile(r'\\.|"')
header_token=re.compile(r':=|[()[\]{}]|\blet\b|\bwhere\b')

def strip_lean_comments(s):
    parts=[]
    at=0
    depth=0
    while match:=noise.search(s,at):
        left,right=match.span()
        if not depth:
            parts.append(s[at:left])
        item=match[0]
        if item=='/-':
            depth+=1
            if depth==1:
                parts.append(' ')
        elif item=='-/' and depth:
            depth-=1
        elif item=='--' and not depth:
            end=s.find('\n',right)
            if end<0:
                return ''.join(parts)
            at=end
            continue
        elif item=='"' and not depth:
            rest=right
            while hit:=strings.search(s,rest):
                rest=hit.end()
                if hit[0]=='"':
                    parts.append('""')
                    break
            at=rest
            continue
        elif not depth:
            parts.append(item)
        if depth:
            parts.append('\n'*s[at:left].count('\n'))
        at=right
    if not depth:
        parts.append(s[at:])
    return ''.join(parts)

def declarations(s):
    source=strip_lean_comments(s)
    items={}
    duplicate=set()
    for f in start.finditer(source):
        depth=0
        for mark in header_token.finditer(source,f.end(),min(f.end()+800,len(source))):
            token=mark[0]
            if token in ('(','[','{'):
                depth+=1
            elif token in (')',']','}'):
                depth-=1
            elif token=='let' and depth==0:
                break
            elif token in (':=','where') and depth==0:
                value=' '.join(source[f.end():mark.start()].split())
                if 10<=len(value)<=700 and ':' in value and '"' not in value and not any(t in value for t in (' theorem ',' lemma ',' def ',' by ')):
                    name=f[1]
                    if name in items:
                        duplicate.add(name)
                    items[name]=value
                break
            if depth<0:
                break
    for name in duplicate:
        items.pop(name,None)
    return items,duplicate

def extract(path,pin,cache):
    found={}
    ambiguous=set()
    with tar_open(path,"r|gz") as tar:
        for entry in tar:
            pieces=entry.name.split('/')
            if (len(pieces)<4 or pieces[1]!='Mathlib' or pieces[2] not in tops or not pieces[-1].endswith('.lean')
                    or not entry.isfile()):
                continue
            assert pieces[0]==f'mathlib4-{pin}'
            file=tar.extractfile(entry)
            text=file.read()
            mark=sha256(text).digest()
            if mark not in cache:
                cache[mark]=declarations(text.decode())
            items,unclear=cache[mark]
            module='.'.join(pieces[1:])[:-5]
            ambiguous.update((module,name) for name in unclear)
            found.update({(module,key):val for key,val in items.items()})
    return found,ambiguous

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-mathlib-published-snapshot-clocks-v1"
VERSIONS = tuple(f"v4.{i}.0" for i in range(29,37))
PER_GAP = 16
CANDIDATE_ADDRESSES = 8
CLOCKS = ("commit","published")
SURFACES = ("absolute","relative")
NOISE = ("sham","date-collision")


def pin_releases(work):
    def rows(name):
        return [line.split("\t") for line in (work/name).read_text().splitlines()]

    declared={ref.rsplit("/",1)[-1]:commit for commit,ref in rows("commit-pins.tsv")}
    committed={commit:date for commit,date in rows("committed.tsv")}
    announcements={tag:(published,url) for tag,published,url in rows("gh-stable-releases.tsv")}
    references={}
    for tag in VERSIONS:
        committed_at=committed[declared[tag]]
        published_at,url=announcements[tag]
        assert committed_at<published_at and url.endswith(f"/releases/tag/{tag}")
        assert len(declared[tag])==40 and re.fullmatch(r"[a-f0-9]{40}",declared[tag])
        references[tag]={"sha":declared[tag],"commit":committed_at,"published":published_at,
                         "archive_sha256":digest(work/f"{tag}.tar.gz"),"official_url":url}
    assert all([references[v][f] for v in VERSIONS]==sorted({references[v][f] for v in VERSIONS})
               for f in CLOCKS)
    return references


def clock_gap(old, new):
    parse=datetime.fromisoformat
    commit,publication=map(parse,(new["commit"],new["published"]))
    elapsed=int((publication-commit).total_seconds())
    minutes=elapsed//120
    cutoff=datetime.fromtimestamp(int(commit.timestamp())+60*minutes,timezone.utc).isoformat().replace("+00:00","Z")
    assert minutes>0 and old["published"]<new["commit"]<=cutoff<new["published"]
    return cutoff,minutes,elapsed


def choose_rows(signature, previous, current, target):
    module,name=target
    old_and_new = previous.keys()&current.keys()
    options=[address for address in old_and_new if address[0]==module and address!=target]
    target_parts=set(re.findall(r"[a-z]+",name.casefold()))
    ordered=sorted(options,key=lambda address:(-len(target_parts&set(re.findall(r"[a-z]+",address[1].casefold()))),
                                               stable(signature+address[1])))
    if len(ordered)>=CANDIDATE_ADDRESSES-1:
        return [target,*ordered[:CANDIDATE_ADDRESSES-1]]
    return []


def fixture(work):
    pins=pin_releases(work)
    cache, tables, unclear = {},{},set()
    for tag in VERSIONS:
        facts, ambiguous=extract(work/f"{tag}.tar.gz",pins[tag]["sha"],cache)
        assert len(facts)>=130000
        tables[tag]=facts
        unclear.update(ambiguous)
    selected=[]
    modules_used=set()
    comparisons=[]
    for previous,current in zip(VERSIONS[:-1],VERSIONS[1:],strict=True):
        old_info,new_info=pins[previous],pins[current]
        cutoff,minutes,gap=clock_gap(old_info,new_info)
        old,new=({k:v for k,v in tables[tag].items() if k not in unclear} for tag in (previous,current))
        different=[addr for addr in old.keys()&new.keys()
                   if re.sub(r"\s+","",old[addr])!=re.sub(r"\s+","",new[addr])]
        proposed=sorted(different,key=lambda addr:stable(PROTOCOL+current+".".join(addr)))
        paired=[]
        for target in proposed:
            if target[0] in modules_used:
                continue
            address_key=stable(PROTOCOL+current+".".join(target))
            addresses=choose_rows(address_key,old,new,target)
            if not addresses:
                continue
            payload=[{"id":stable(tag+".".join(address)),"version":tag,"module":address[0],"name":address[1],
                      "statement":table[address],**{clock:pins[tag][clock] for clock in CLOCKS}}
                      for address in addresses for tag,table in ((previous,old),(current,new))]
            payload.sort(key=lambda item:stable(address_key+item["id"]))
            assert len({p["id"] for p in payload})==len(payload)==16
            same=[p for p in payload if [p["module"],p["name"]]==list(target)]
            selected_ids={}
            for clock in CLOCKS:
                exact=max((p for p in same if p[clock]<=cutoff),key=lambda p:p[clock])
                selected_ids[clock]=exact["id"]
            assert selected_ids["commit"]!=selected_ids["published"]
            # A fixed competing row gains only a review timestamp in the collision variant.
            decoy=next(row["id"] for row in payload if row["version"]==current and
                       row["id"] not in selected_ids.values())
            paired.append({"id":address_key,"module":target[0],"name":target[1],"older":previous,"newer":current,
                           "clock_targets":selected_ids,"cutoff":cutoff,"relative_minutes":minutes,
                           "release_gap_seconds":gap,"review_decoy":decoy,"records":payload})
            modules_used.add(target[0])
            if len(paired)==PER_GAP:
                break
        assert len(paired)==PER_GAP
        selected.extend(paired)
        comparisons.append({"older":previous,"newer":current,"changed_headers":len(different),
                            "clock_gap_seconds":gap,"questions":len(paired)})
    assert len(selected)==len(modules_used)==PER_GAP*(len(VERSIONS)-1)
    outcome=work/"mathlib-clock-inputs.json"
    write_json(outcome,selected)
    public=[]
    for row in selected:
        public.append({k:v for k,v in row.items() if k!="records"}|
                      {"records":[{k:v if k!="statement" else stable(v) for k,v in r.items()} for r in row["records"]]})
    write_json(work/"mathlib-clock-manifest.json",{"protocol":PROTOCOL,"scope":"eight minor snapshots",
        "snapshot_count":len(pins),"pins":pins,"release_transitions":comparisons,"source_ambiguities":len(unclear),
        "source_decl_counts":{tag:len(table) for tag,table in tables.items()},"input_sha256":digest(outcome),
        "clocks":CLOCKS,"surfaces":SURFACES,"noise":NOISE,"cases":public})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    fixture(p.parse_args().work)
