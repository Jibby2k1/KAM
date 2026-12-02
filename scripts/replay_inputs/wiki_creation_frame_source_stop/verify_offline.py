"""Reproduce the registered E195 source stop from exact private metadata envelopes only."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import qualify_metadata as q
from capture_logs import DAYS, digest, exclusive, need, serialize


DISCOVERY="9957644d0c81a41344cd46f141037b892e3a213ac6e65edc1679313f59823c08"


def replay(args):
    first,events=q.replay_discovery(args.discovery,DISCOVERY)
    result=q.read(args.original/"metadata-qualification.json",args.expected_sha)
    recs=result["official_metadata_request_records"]
    need(first["attempts"]==4 and first["response_bytes_read"]==74111 and
         len(recs)==27 and result["network_attempts_total_including_discovery"]==31
         and result["metadata_actual_bytes_including_discovery"]==205290,"known transport coverage differs")
    path=args.original/"metadata-private"
    phase=Counter()
    body_fields={"user","userid","comment","parsedcomment","content","text","*"}
    recent={}
    historical={}
    pages={}
    for n,r in enumerate(recs,first["attempts"]+1):
        need(r["attempt"]==n and r["http_status"]=="http-200","unexpected inspected attempt")
        raw=(path/f"response-{n:03d}.json").read_bytes()
        need(len(raw)==r["received_bytes"] and digest(raw)==r["response_sha256"],"response digest or actual byte bound differs")
        phase[r["phase"]]+=1
        payload=json.loads(raw)["query"]
        for p in payload["pages"]:
            if p.get("missing") or p.get("ns")!=0:
                continue
            k=p["pageid"]
            if r["phase"]=="shared-current-page-identity":
                pages[k]=p
            else:
                rev=p["revisions"][0]
                need(all(set(s).isdisjoint(body_fields) for s in rev.get("slots",{}).values())
                     and set(rev).isdisjoint(body_fields),"metadata-only wire assertion failed")
                if r["phase"]=="per-page-cutoff-revision":
                    need(k not in historical,"duplicate historical attempt")
                    historical[k]=rev
                elif r["phase"]=="shared-current-revision-metadata":
                    need(k not in recent,"duplicate latest attempt")
                    recent[k]=rev
                else:
                    raise ValueError("Unexpected observed response phase")

    blocked_titles,blocked_pages,headings,provenance=q.prior_sources(args)
    need(provenance==result["old_source_index_provenance"],"known prior metadata commitments differ")
    counts={}
    all_seen=set()
    for day in DAYS:
        selected=[]
        for e in events[day]["events"]:
            p=e.get("logpage")
            current=pages.get(p)
            if (current is None or e["pageid"]!=p or current.get("redirect")
                or current["contentmodel"]!="wikitext" or q.fold(e["title"])!=q.fold(current["title"])
                or p in all_seen):
                continue
            all_seen.add(p)
            score=digest(("\x1f".join([q.SALT,day,str(p),str(e["logid"])] )).encode())
            selected.append((score,p,current["title"]))
        chosen=sorted(selected)[:q.SHORTLIST]
        count=Counter()
        for _,page,title in chosen:
            if q.fold(title) in blocked_titles or page in blocked_pages or q.heading_hit(title,headings):
                count["prior"]+=1
                continue
            cutoff=historical[page] if recent[page]["timestamp"]>q.CUTOFF else recent[page]
            need(cutoff["timestamp"]<=q.CUTOFF,"out-of-order clock in historical revision")
            slot=cutoff["slots"]["main"]
            need(slot["contentmodel"]=="wikitext" and len(slot["sha1"])==40 and
                 type(slot["size"]) is int and all(x in "0123456789abcdef" for x in slot["sha1"]),
                 "cutoff content checksum and size metadata missing")
            count["known_size_within"]+=int(12000<=slot["size"]<=192000)
            count["known_size_below"]+=int(slot["size"]<12000)
        need(len(chosen)==16 and count["known_size_below"]+count["known_size_within"]==16 and not count["prior"],
             "complete new metadata size funnel was not reproduced")
        counts[day]=dict(count)
    capped={d:v["known_size_within"] for d,v in counts.items()}
    need(capped==result["cutoff_size_pass_by_day"] and sum(capped.values())==10
          and all(n<q.MIN_DAY for n in capped.values()) and not sum(result["cutoff_uncertain_by_day"].values()),
          "known-size source bound differs")
    report={"replayed_count_funnel_by_day":counts,"source_bound_fails_total_and_each_day":True,
            "capture_commitment_sha256":args.expected_sha,"no_body_fields_in_revision_envelopes":True,
            "observed_request_phase_counts":dict(phase),"official_response_bytes_read_for_replay":0,
            "generated_path_or_model_outputs_opened":False,"raw_metadata_exported":False}
    exclusive(args.output,serialize(report))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("discovery","original","prior-e158","e176","wikitext-index","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--expected-sha",required=True)
    replay(p.parse_args())
