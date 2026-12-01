"""Verify frozen Wikidata snapshot bodies and only tally matched English alias ownership."""
import argparse
from collections import Counter
from hashlib import sha1,sha256
import json
from pathlib import Path
import subprocess
from unicodedata import normalize
from urllib.parse import urlencode


def raw(p):
    return json.loads(p.read_bytes())


def save(path,doc):
    path.write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")


def select(meta, rules, work):
    rows=raw(work/"history-receipt.json")
    docs={}
    for group in meta["groups"]:
        name=group["id"]
        selected=[r for r in rows if r["group"]==name]
        assert len(selected)==len(group["titles"])*2
        available=[]
        for title in group["titles"]:
            per=[r for r in selected if r["requested_title"]==title]
            assert len(per)==2
            if all(r.get("eligible_body") for r in per):
                available.extend(per)
        complete=len(selected)==len(available)
        docs[name]={"cohort":"primary" if complete else "identity-complete sensitivity","scan":available,
                    "eligible_identities":len(available)//2,"scoped_identities":len(group["titles"])}
    assert sum(d["cohort"]=="primary" for d in docs.values())>=3
    assert sum(len(d["scan"]) for d in docs.values())<=28
    save(work/"selected-bodies.json",{"metadata_sha256":sha256((work/"history-receipt.json").read_bytes()).hexdigest(),
                "body_protocol_sha256":sha256(rules.read_bytes()).hexdigest(),"groups":docs})


def normalized(s):
    return " ".join(normalize("NFKC",s).casefold().split())


def ownership(items,alias_inclusive):
    labels={}
    for entity, record in items.items():
        names=[record["labels"].get("en",{}).get("value","")]
        if alias_inclusive:
            names.extend(a["value"] for a in record["aliases"].get("en",[]))
        for name in {normalized(n) for n in names if n and normalized(n)}:
            labels.setdefault(name,set()).add(entity)
    return labels


def tally(early,late):
    cases={"stable_single_owners":[],"strict_1_to_2":[],"strict_2_to_1":[],"now_present_single":[],"now_absent_single":[]}
    for name in sorted(set(early)|set(late)):
        a,b=early.get(name,set()),late.get(name,set())
        if a==b and len(a)==1:
            cases["stable_single_owners"].append(a)
        if len(a)==1 and len(b)==2 and a<b:
            cases["strict_1_to_2"].append(b)
        if len(a)==2 and len(b)==1 and b<a:
            cases["strict_2_to_1"].append(a)
        if not a and len(b)==1:
            cases["now_present_single"].append(b)
        if len(a)==1 and not b:
            cases["now_absent_single"].append(a)
    stable=cases["stable_single_owners"]
    return {k:len(v) for k,v in cases.items()}|{
        "change_candidates_with_disjoint_stable_control":{
           key:sum(any(not owner & other for other in stable) for owner in roles)
           for key,roles in cases.items() if key!="stable_single_owners"},
        "distinct_names_at_both_dates":[len(early),len(late)]}


def fetch_one(meta,row,dest):
    params={"action":"query","format":"json","formatversion":2,"maxlag":meta["requests"]["maxlag"],
            "prop":"revisions","revids":row["rev"],"rvslots":"main",
            "rvprop":"ids|timestamp|sha1|content|contentmodel"}
    url=meta["api"]+"?"+urlencode(params)
    args=["curl","--silent","--show-error","--max-time",str(meta["requests"]["request_timeout_seconds"]),
          "--max-filesize","4000000","--user-agent",meta["requests"]["user_agent"],
          "--write-out","%{http_code}","--output",str(dest),url]
    response=subprocess.run(args,check=False,capture_output=True,text=True)
    if response.returncode or response.stdout.strip()!="200":
        raise ValueError(f"source request stopped with HTTP {response.stdout}, status {response.returncode}")
    obj=raw(dest)
    if "error" in obj:
        raise ValueError("source reported "+str(obj["error"].get("code")))
    pages=obj["query"]["pages"]
    page,=pages
    assert page["title"]==row["qid"] and page["ns"]==0
    rev,=page["revisions"]
    assert rev["revid"]==row["rev"] and rev["sha1"]==row["publisher_sha1"] and rev["timestamp"]==row["timestamp"]
    content=rev["slots"]["main"]["content"]
    utf8=content.encode("utf-8")
    assert len(utf8)==row["size"] and sha1(utf8).hexdigest()==row["publisher_sha1"]
    data=json.loads(content)
    assert data["id"]==row["qid"]
    return {"labels":data["labels"],"aliases":data["aliases"]}, sha256(utf8).hexdigest()


def bodies(meta, protocol, work):
    selection=raw(work/"selected-bodies.json")
    assert selection["body_protocol_sha256"]==sha256(protocol.read_bytes()).hexdigest()
    assert selection["metadata_sha256"]==sha256((work/"history-receipt.json").read_bytes()).hexdigest()
    vault=work/"private-verified-bodies"
    vault.mkdir(mode=0o700,exist_ok=True)
    assert tally({"cue":{"A"},"control":{"C"}},{"cue":{"A","B"},"control":{"C"}})[
        "change_candidates_with_disjoint_stable_control"]["strict_1_to_2"]==1
    results={}
    for name,g in selection["groups"].items():
        entry={k:v for k,v in g.items() if k!="scan"}
        cuts=sorted({r["cutoff"] for r in g["scan"]})
        assert len(cuts)==2
        pins=[]
        projected={k:{} for k in cuts}
        for r in g["scan"]:
            target=vault/f"{r['qid']}-{r['rev']}.json"
            data,sha=fetch_one(meta,r,target)
            projected[r["cutoff"]][r["qid"]]=data
            pins.append({k:r[k] for k in ("qid","cutoff","timestamp","rev","size","publisher_sha1")}|{"utf8_sha256":sha})
        entry["fixed_revisions"]=pins
        assert set(projected[cuts[0]])==set(projected[cuts[1]])
        entry["labels_and_aliases"]=tally(*(ownership(projected[d],True) for d in cuts))
        entry["label_only"]=tally(*(ownership(projected[d],False) for d in cuts))
        results[name]=entry
        print(name,entry["labels_and_aliases"],flush=True)
    n=sum(r["cohort"]=="primary" and r["labels_and_aliases"][
          "change_candidates_with_disjoint_stable_control"]["strict_1_to_2"]>0 for r in results.values())
    save(work/"aggregate.json",{"protocol_sha256":selection["body_protocol_sha256"],
                "groups":results,"complete_group_gate_pass":n>=2,
                "complete_groups_with_strict_matching_change":n,
                "bodies_verified":sum(len(g["fixed_revisions"]) for g in results.values())})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("select","body"))
    for f in ("work","metadata","protocol"):
        p.add_argument(f"--{f}",type=Path,required=True)
    a=p.parse_args()
    meta=raw(a.metadata)
    assert raw(a.protocol)["metadata_protocol_sha256"]==sha256(a.metadata.read_bytes()).hexdigest()
    (select if a.stage=="select" else bodies)(meta,a.protocol,a.work)
