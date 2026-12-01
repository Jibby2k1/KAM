"""Freeze public film-title revision metadata and bounded creation checks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from bodies import ownership,raw,save,tally
from project import check_projection
from resolve import call,history


def lookup(spec,work):
    names=[t for g in spec["groups"] for t in g["titles"]]
    assert len(names)==len(set(names))==15
    result,payload=call(spec,{"action":"wbgetentities","sites":"enwiki","titles":"|".join(names),
                            "props":"sitelinks","sitefilter":"enwiki"},work/"exact-title-source.json")
    if payload is None:
        raise ValueError(f"Title mapping stopped: {result}")
    mapped={}
    for qid,row in payload["entities"].items():
        if not re.fullmatch(r"Q[1-9][0-9]*",qid):
            continue
        name=row.get("sitelinks",{}).get("enwiki",{}).get("title")
        if name in names:
            assert name not in mapped
            mapped[name]=qid
    previous=raw(HERE.parent/"audited-v1/resolve-receipt.json")
    assert not(set(previous["mapping"].values())&set(mapped.values()))
    assert len(mapped)==len(set(mapped.values()))
    save(work/"resolve-receipt.json",{"metadata_scope_admitted":True,"mapping":mapped,
                                     "response":result,"exact_names":len(mapped),"fixed_names":len(names)})
    print("Exact canonical titles",len(mapped),flush=True)


def lineage(spec,work):
    rows=raw(work/"history-receipt.json")
    assert len(rows)==30
    missing=sorted({x["qid"] for x in rows if x.get("qid") and "rev" not in x})
    assert len(missing)*2<=spec["requests"]["lineage_request_cap"]
    observed={}
    for qid in missing:
        status,data=call(spec,{"action":"query","prop":"revisions","titles":qid,"rvdir":"newer","rvlimit":1,
                              "rvprop":"ids|timestamp"},work/f"lineage-revisions-{qid}.json")
        if data is None:
            raise ValueError(f"Lineage stopped: {status}")
        pages,=data["query"]["pages"]
        row,=pages["revisions"]
        assert pages["title"]==qid
        log,details=call(spec,{"action":"query","list":"logevents","letitle":qid,"ledir":"newer",
                               "lelimit":50,"leprop":"ids|type|timestamp"},work/f"lineage-logs-{qid}.json")
        if details is None:
            raise ValueError(f"Logs stopped: {log}")
        types={x["type"] for x in details["query"]["logevents"]}
        accepted=(row["parentid"]==0 and "continue" not in details
                 and not(types&{"delete","move","import","merge","suppress"}))
        observed[qid]={"parent_zero":row["parentid"]==0,"first_recorded_revision":row["revid"],
                       "first_recorded_timestamp":row["timestamp"],"public_log_types":sorted(types),
                       "public_log_complete":"continue" not in details,"admissible_before":accepted,
                       "revision_read_receipt":status,"log_read_receipt":log}
    save(work/"lineage-receipt.json",observed)
    print("Bounded lineage groups",len(observed),flush=True)


def score(spec,work):
    source=raw(work/"history-receipt.json")
    chron=raw(work/"lineage-receipt.json")
    results={}
    request_slots=0
    for group in spec["groups"]:
        name=group["id"]
        rows=[r for r in source if r["group"]==name]
        assert len(rows)==6
        receipt=[]
        scope={}
        date_states={d:{} for d in group["cutoffs"]}
        complete=all(
          row.get("eligible_body") or (
              "rev" not in row and chron.get(row["qid"],{}).get("admissible_before")
              and chron[row["qid"]]["first_recorded_timestamp"]>row["cutoff"])
          for row in rows
        )
        if not complete:
            results[name]={"complete":False,"revisions_eligible":sum(bool(r.get("eligible_body")) for r in rows),
                           "verified_body_pins":[],"body_requests_skipped_for_unresolved_group":True}
            print(name,False,None,flush=True)
            continue
        for row in rows:
            qid,cutoff=row["qid"],row["cutoff"]
            oldest=chron.get(qid,{})
            recorded_absence=oldest.get("admissible_before") and oldest["first_recorded_timestamp"]>cutoff
            if row.get("eligible_body"):
                request_slots+=2
                assert request_slots<=spec["requests"]["historical_projection_request_cap"]
                published,pin=check_projection(row,spec,work)
                date_states[cutoff][qid]=published
                state="verified published projection"
                receipt.append(pin)
            elif "rev" not in row and recorded_absence:
                state="before first eligible recorded revision"
            else:
                state="unresolved"
                complete=False
            scope.setdefault(cutoff,{})[row["requested_title"]]=state
        result={"complete":complete,"states":scope,"verified_body_pins":receipt}
        if complete:
            for title,include in (("labels_and_aliases",True),("canonical_labels",False)):
                result[title]=tally(*(ownership(date_states[t],include) for t in group["cutoffs"]))
        results[name]=result
        print(name,complete,result.get("labels_and_aliases",{}).get("strict_1_to_2"),flush=True)
    n=sum(r["complete"] and r["labels_and_aliases"]["change_candidates_with_disjoint_stable_control"][
          "strict_1_to_2"]>0 for r in results.values())
    save(work/"aggregate.json",{"protocol_sha256":sha256((HERE/"protocol.json").read_bytes()).hexdigest(),
           "qualifying_groups":n,"advance_to_typed_pilot":n>=2,"group_rows":results,
           "first_ever_public_clock_verified":False,"reader_scores_run":False})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("lookup","history","lineage","score"))
    ap.add_argument("--work",required=True,type=Path)
    a=ap.parse_args()
    a.work.mkdir(exist_ok=True,mode=0o700)
    {"lookup":lookup,"history":history,"lineage":lineage,"score":score}[a.phase](raw(HERE/"protocol.json"),a.work)
