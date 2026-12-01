"""Bounded exact metadata-only Wikidata entity and historical snapshot discovery."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlencode


def call(spec, params, output):
    url=spec["api"]+"?"+urlencode({"format":"json","formatversion":2,"maxlag":spec["requests"]["maxlag"]}|params)
    policy=spec["requests"]
    args=["curl","--silent","--show-error","--max-time",str(policy["request_timeout_seconds"]),
          "--max-filesize","262144","--user-agent",policy["user_agent"],
          "--write-out","%{http_code}","--output",str(output),url]
    res=subprocess.run(args,capture_output=True,text=True,check=False)
    status=res.stdout.strip()
    receipt={"http":status,"transport_status":res.returncode,"response_sha256":sha256(output.read_bytes()).hexdigest()
             if output.is_file() else None}
    if res.returncode or status!="200":
        return receipt,None
    payload=json.loads(output.read_bytes())
    if "error" in payload:
        receipt["api_error_code"]=payload["error"].get("code")
        return receipt,None
    return receipt,payload


def resolve(spec,root):
    canonical=lambda s: " ".join(s.replace("_"," ").split())
    titles=[title for group in spec["groups"] for title in group["titles"]]
    assert len(titles)==len(set(titles))==16
    request={"action":"wbgetentities","sites":"enwiki","titles":"|".join(titles),
             "props":"sitelinks","sitefilter":"enwiki"}
    receipt,obj=call(spec,request,root/"canonical-entities.json")
    names={}
    if obj is not None:
        assert "entities" in obj
        for ident, row in obj["entities"].items():
            if not re.fullmatch(r"Q[1-9][0-9]*",ident):
                continue
            label=row.get("sitelinks",{}).get("enwiki",{}).get("title")
            if label and canonical(label) in titles:
                assert canonical(label) not in names
                names[canonical(label)]=ident
        assert len(set(names.values()))==len(names)
    out={"metadata_mapping_requests":1,"response":receipt,"title_count":16,
         "titles_with_exact_sitelinks":len(names),"mapping":names,
         "metadata_scope_admitted":obj is not None}
    (root/"resolve-receipt.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(receipt,len(names))


def history(spec,root):
    mapping=json.loads((root/"resolve-receipt.json").read_bytes())
    assert mapping["metadata_scope_admitted"]
    assert len(mapping["mapping"])<=16
    ledger=[]
    for group in spec["groups"]:
        for title in group["titles"]:
            ident=mapping["mapping"].get(title)
            for date in group["cutoffs"]:
                row={"group":group["id"],"requested_title":title,"qid":ident,"cutoff":date}
                if ident is not None:
                    request={"action":"query","prop":"revisions","titles":ident,"rvstart":date,
                             "rvdir":"older","rvlimit":1,"rvprop":"ids|timestamp|size|sha1"}
                    dest=root/f"{ident}-{date[:10]}.json"
                    receipt,payload=call(spec,request,dest)
                    row|=receipt
                    if payload is None:
                        ledger.append(row)
                        print("Stopped at",receipt)
                        save_history(root,ledger)
                        return
                    pages=payload.get("query",{}).get("pages",[])
                    assert len(pages)==1 and pages[0]["title"]==ident
                    revisions=pages[0].get("revisions",[])
                    if revisions:
                        assert len(revisions)==1
                        rev=revisions[0]
                        assert rev["timestamp"]<=date and 0<rev["revid"]
                        row|={"rev":rev["revid"],"timestamp":rev["timestamp"],
                              "size":rev.get("size"),"publisher_sha1":rev.get("sha1")}
                        row["eligible_body"] = (row["size"] is not None and
                                                0<row["size"]<=spec["requests"]["source_size_ceiling_bytes"] and
                                                bool(row["publisher_sha1"]))
                ledger.append(row)
    save_history(root,ledger)


def save_history(root,ledger):
    (root/"history-receipt.json").write_text(json.dumps(ledger,indent=2,sort_keys=True)+"\n")
    print(len(ledger),sum(x.get("eligible_body",False) for x in ledger))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("resolve","history"))
    p.add_argument("--protocol",required=True,type=Path)
    p.add_argument("--work",required=True,type=Path)
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,mode=0o700)
    specification=json.loads(a.protocol.read_bytes())
    (resolve if a.stage=="resolve" else history)(specification,a.work)
