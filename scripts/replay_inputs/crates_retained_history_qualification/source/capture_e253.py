"""Fresh bounded E253 release history replay on the exact sealed E250 identity roster."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys


HERE=Path(__file__).resolve().parent
OLD=HERE/"upstream-e250"
sys.path.insert(0,str(OLD))
from oracle_e250 import LOCK as ORACLE_LOCK, Stop, alias, history_urls, jd, need, owner_tokens, owner_url, panels, repo_key
from replay_e250 import commit, reflect
from transport_e253 import Capture, check_url, save


def pin(data):
    return sha256(data).hexdigest()


def read_verified(path, expected):
    data=path.read_bytes()
    need(pin(data)==expected,"registered-file-pin-mismatch")
    return jd(data)


def config():
    lock=jd((HERE/"SOURCE_LOCK_E253.json").read_bytes())
    fixed=lock["frozen"]
    need(pin((OLD/"E250_STAGE.sha256").read_bytes())==fixed["e250_stage_sha256"] and
         pin((OLD/"SOURCE_LOCK_E250.json").read_bytes())==fixed["e250_source_lock_sha256"],
         "prior-e250-source-lock-changed")
    for line in (OLD/"E250_STAGE.sha256").read_text().splitlines():
        sha,name=line.split("  ",1)
        need(not name.startswith(".") and "/" not in name and pin((OLD/name).read_bytes())==sha,
             "prior-e250-typed-or-identity-source-changed")
    identity=read_verified(HERE/"E250_IDENTITY_REFERENCE.json",fixed["e250_identity_sha256"])
    previous=read_verified(HERE/"E250_AGGREGATE_REFERENCE.json",fixed["e250_aggregate_sha256"])
    cap=lock["transport"]
    n=sum(fixed["panel_counts"].values())
    need(previous["reason"]=="per-response-byte-cap" and previous["transport"]["attempts"]==155
         and previous["transport"]["complete_responses"]==154
         and previous["transport"]["phase_attempts"]=={"census":16,"history-1":36,"owners-before":103}
         and fixed["e250_history_grade_reached"] is False and n==36
         and cap["max_owner_refresh"]==cap["max_owner_rechecks"]==n
         and cap["publication_rounds"]==ORACLE_LOCK["publication_rounds"]==2
         and cap["max_fresh_history"]==2*n*cap["publication_rounds"]==144
         and cap["max_http_attempts"]==2*n+cap["max_fresh_history"]+cap["max_transient_retries_total"]==232
         and cap["max_sparse_history_bytes"]==4*2**20 and cap["max_api_history_bytes"]==6*2**20
         and cap["max_owner_body_bytes"]==128*2**10 and cap["max_all_body_bytes"]==96*2**20
         and cap["minimum_seconds_between_attempts"]==1.25 and cap["max_seconds"]==1500
         and cap["request_socket_timeout_seconds"]==12 and cap["redirects"]==0
         and ORACLE_LOCK["max_rows_per_history"]==fixed["max_rows_per_history"]==512,
         "prospective E253 budget, science, or prior stopped decision changed")
    return lock,identity


def authenticate_roster(path, lock, identity):
    target=lock["frozen"]
    need(path.stat().st_size==target["e250_roster_file_bytes"],"exact-e250-roster-file-size-changed")
    roster=read_verified(path,target["e250_roster_file_sha256"])
    expected=target["e250_canonical_roster_sha256"]
    need(commit(roster)==expected==identity["roster_sha256"] and roster["status"]==identity["status"]=="sealed-identity-plan"
         and roster["study"]==ORACLE_LOCK["study"] and roster["identity_components"]==target["identity_components"]
         ==identity["identity_components"]==len(roster["all_groups"])
         and roster["tally"]==identity["census_counts"]
         and roster["tally"]["candidate_names"]==target["canonical_names"]
         and roster["owner_exclusions"]==identity["owner_exclusions"]
         and roster["reservation_components"]==identity["reservation_components"]
         and {k:len(v) for k,v in roster["panels"].items()}==target["panel_counts"]==identity["panel_counts"],
         "exact-e250-roster-or-identity-summary-mismatch")
    chosen=panels(roster["all_groups"])
    seen_packages=set()
    seen_tokens=set()
    requests={}
    basic={"members","representative","reserved","tokens"}
    extended=basic|{"api_url","index_url","owner_recheck_url","before_owner_tokens","expected_repository"}
    for role,group in roster["panels"].items():
        need([{f:r[f] for f in basic} for r in group]==chosen[role],"frozen-e250-component-selection-changed")
        for row in group:
            n=row["representative"]
            k=alias(n)
            repo=row["expected_repository"]
            need(set(row)==extended and len(repo)==2 and list(repo_key("https://github.com/"+"/".join(repo)))==repo
                 and row["reserved"] is False and k in row["members"]
                 and isinstance(row["before_owner_tokens"],list) and row["before_owner_tokens"]
                 and set(row["before_owner_tokens"])<=set(row["tokens"])
                 and not seen_packages.intersection(row["members"]) and not seen_tokens.intersection(row["tokens"]),
                 "frozen-e250-component-membership-or-owner-scope-changed")
            seen_packages.update(row["members"])
            seen_tokens.update(row["tokens"])
            a,b=history_urls(n)
            c=owner_url(n)
            need((row["api_url"],row["index_url"],row["owner_recheck_url"])==(a,b,c),
                 "registered-e250-request-route-changed")
            for kind,u in (("api",a),("index",b),("owner",c)):
                check_url(u,kind)
            requests[n]=(a,b,c)
    need(len(requests)==sum(target["panel_counts"].values()),"frozen-e250-request-count-incomplete")
    return roster, requests


def run(capture, roster, requests, lock):
    representative={r["representative"]:r for group in roster["panels"].values() for r in group}
    need(set(requests)==set(representative) and len(requests)==lock["transport"]["max_owner_refresh"],
         "registered-e253-roster-denominator-changed")
    names=sorted(requests)
    prior=lock["frozen"]["e250_canonical_roster_sha256"]
    owner_rejections=Counter()
    fresh={}
    for name in names:
        key=capture.fetch("owners-refresh","owner",requests[name][2])
        try:
            observed=sorted(owner_tokens(capture.read(key)))
        except (Stop,TypeError,KeyError,AttributeError) as err:
            owner_rejections[str(err) if isinstance(err,Stop) else "unrecognized-owner-schema"]+=1
            continue
        if observed!=representative[name]["before_owner_tokens"]:
            owner_rejections["owner-tokens-differ-from-e250"]+=1
        fresh[name]=key
    total_errors=sum(owner_rejections.values())
    owner_receipt={"status":"owner-refresh-exact" if not total_errors else "owner-refresh-stop",
                   "e250_roster_sha256":prior,"owners_expected":len(names),
                   "owners_exact":len(names)-total_errors,"owner_rejections":dict(owner_rejections),
                   "history_requests_before_refresh_seal":0,"prior_response_bytes_reused":0}
    refresh_file=capture.directory/"current-owners-safe.json"
    save(refresh_file,owner_receipt)
    refresh_sha=pin(refresh_file.read_bytes())
    if total_errors:
        return {**owner_receipt,"current_owner_receipt_sha256":refresh_sha}
    need(len(fresh)==len(names),"incomplete-fresh-owner-set")
    histories={name:[] for name in names}
    for round_n in range(1,lock["transport"]["publication_rounds"]+1):
        for name in names:
            a,b,_=requests[name]
            pair=tuple(capture.fetch(f"history-{round_n}",k,u) for k,u in (("api",a),("index",b)))
            histories[name].append(pair)
    owners={}
    for name in names:
        owners[name]=capture.fetch("owners-recheck","owner",requests[name][2])
    fresh_body={name:tuple(tuple(capture.read(i) for i in pair) for pair in histories[name]) for name in names}
    final={name:capture.read(i) for name,i in owners.items()}
    result=reflect(roster,fresh_body,final)
    return {**result,"e250_roster_sha256":prior,"current_owner_receipt_sha256":refresh_sha,
            "prior_response_bytes_reused":0,"e250_history_grade_reached":False}


def main(args):
    lock,identity=config()
    verify,requests=authenticate_roster(args.roster,lock,identity)
    if args.verify_roster_only:
        print(json.dumps({"e250_roster_sha256":commit(verify),"verified_representatives":len(requests),
                          "fresh_network_requests":0},sort_keys=True))
        return
    need(args.output is not None,"fresh-capture-output-required")
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    transport=Capture(args.output,lock["transport"])
    def on_deadline(_signum,_frame):
        raise Stop("transport-wall-budget")
    previous=signal.signal(signal.SIGALRM,on_deadline)
    signal.setitimer(signal.ITIMER_REAL,lock["transport"]["max_seconds"])
    try:
        result=run(transport,verify,requests,lock)
    except Stop as err:
        result={"status":"transport-or-schema-stop","reason":str(err)}
    except (TypeError,KeyError,AttributeError):
        result={"status":"transport-or-schema-stop","reason":"unrecognized-metadata-schema"}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)
    out={"study":lock["study"],"identity_census_requests":0,"prior_response_bytes_reused":0,
         "e250_roster_sha256":lock["frozen"]["e250_canonical_roster_sha256"],**result,
         "transport":transport.summary()}
    save(args.output/"aggregate-safe.json",out)
    print(json.dumps(out,sort_keys=True),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--roster",required=True,type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--verify-roster-only",action="store_true")
    main(p.parse_args())
