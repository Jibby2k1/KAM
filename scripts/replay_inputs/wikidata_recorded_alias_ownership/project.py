"""Cross-check pinned Wikidata entity projections through two official read interfaces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

from bodies import ownership,raw,save,tally


def get(path,url,spec):
    if not path.is_file():
        opts=["curl","--silent","--show-error","--max-time","12","--max-filesize","4000000",
              "--user-agent",spec["requests"]["user_agent"],"--output",str(path),"--write-out","%{http_code}"]
        r=subprocess.run(opts+[url],capture_output=True,text=True,check=False)
        if r.returncode or r.stdout.strip()!="200":
            raise ValueError(f"projection stopped HTTP {r.stdout} transport {r.returncode}")
    result=raw(path)
    if "error" in result:
        raise ValueError(f"API status {result['error'].get('code')}")
    return result


def projection(entity):
    assert entity.get("type","item")=="item"
    return {"labels":{"en":entity.get("labels",{}).get("en",{})},
            "aliases":{"en":entity.get("aliases",{}).get("en",[])}}


def check_projection(row,spec,work):
    qid,rev=row["qid"],row["rev"]
    api_params={"action":"query","format":"json","formatversion":2,"maxlag":spec["requests"]["maxlag"],
                "prop":"revisions","revids":rev,"rvslots":"main","rvprop":"ids|timestamp|sha1|content|contentmodel"}
    v_dir=work/"private-verified-bodies"
    v_dir.mkdir(mode=0o700,exist_ok=True)
    first=v_dir/f"{qid}-{rev}.json"
    api=get(first,spec["api"]+"?"+urlencode(api_params),spec)
    page,=api["query"]["pages"]
    revision,=page["revisions"]
    assert page["title"]==qid and page["ns"]==0
    assert revision["revid"]==rev and revision["sha1"]==row["publisher_sha1"] and revision["timestamp"]==row["timestamp"]
    slot=revision["slots"]["main"]
    assert slot["contentmodel"]=="wikibase-item" and slot["contentformat"]=="application/json"
    primary=json.loads(slot["content"])
    assert primary["id"]==qid
    p=projection(primary)
    second=v_dir/f"entity-{qid}-{rev}.json"
    if not second.exists() and (work/"exact-entity-json-probe.json").exists():
        probe=work/"exact-entity-json-probe.json"
        single=raw(probe).get("entities",{}).get(qid,{})
        if single.get("lastrevid")==rev and single.get("modified")==row["timestamp"]:
            second.write_bytes(probe.read_bytes())
    uri=f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json?revision={rev}"
    dedicated=get(second,uri,spec)
    assert set(dedicated["entities"])=={qid}
    assert dedicated["entities"][qid]["id"]==qid
    d=dedicated["entities"][qid]
    assert d["lastrevid"]==rev and d["modified"]==row["timestamp"]
    assert projection(d)==p
    receipt={k:row[k] for k in ("qid","rev","timestamp","cutoff","publisher_sha1","size")}
    receipt|={"action_api_response_sha256":sha256(first.read_bytes()).hexdigest(),
              "entity_data_response_sha256":sha256(second.read_bytes()).hexdigest(),
              "en_projection_sha256":sha256(json.dumps(p,ensure_ascii=False,sort_keys=True,
                                        separators=(",",":")).encode()).hexdigest()}
    return p,receipt


def main(args):
    spec=raw(args.metadata)
    selected=raw(args.work/"selected-bodies.json")
    assert selected["metadata_sha256"]==sha256((args.work/"history-receipt.json").read_bytes()).hexdigest()
    assert selected["body_protocol_sha256"]==sha256(args.body.read_bytes()).hexdigest()
    manifest={}
    for name, group in selected["groups"].items():
        dates=sorted({r["cutoff"] for r in group["scan"]})
        assert len(dates)==2
        projections={d:{} for d in dates}
        pins=[]
        for row in group["scan"]:
            view, pin=check_projection(row,spec,args.work)
            projections[row["cutoff"]][row["qid"]]=view
            pins.append(pin)
        assert set(projections[dates[0]])==set(projections[dates[1]])
        table={k:v for k,v in group.items() if k!="scan"}
        table["revisions_verified"]=pins
        for kind,inclusive in (("labels_and_aliases",True),("label_only",False)):
            table[kind]=tally(*(ownership(projections[date],inclusive) for date in dates))
        manifest[name]=table
        t=table["labels_and_aliases"]
        print(name,len(pins),t["strict_1_to_2"],t["now_present_single"],flush=True)
    count=sum(g["cohort"]=="primary" and
              g["labels_and_aliases"]["change_candidates_with_disjoint_stable_control"]["strict_1_to_2"]>0
              for g in manifest.values())
    save(args.work/"projection-aggregate.json",
         {"projection_protocol_sha256":sha256(args.projection.read_bytes()).hexdigest(),
          "metadata_protocol_sha256":sha256(args.metadata.read_bytes()).hexdigest(),
          "body_protocol_sha256":selected["body_protocol_sha256"],
          "snapshots_verified":sum(len(g["revisions_verified"]) for g in manifest.values()),
          "matched_groups":count,"body_advance":count>=2,
          "stored_bytes_identified":False,"first_public_clock_verified":False,"groups":manifest})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","metadata","body","projection"):
        p.add_argument(f"--{name}",type=Path,required=True)
    main(p.parse_args())
