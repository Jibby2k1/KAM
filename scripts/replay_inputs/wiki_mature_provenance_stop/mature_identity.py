"""Bounded mature Wiki metadata/history census, with no candidate body fields."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from preflight_index import MONTHS, OLDID


FRAME="9b3319d27adc31bd9310fe91381fbfec1334eae0eb0cd93973bca132e0bf6916"
OLD_TEST="5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
OLD_VALID="204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
E195_PUB="3a140f5474e413ec0ec17529ca8f23eceae980c47ddb8b99c5810abb0d077302"
E195_DISC="9957644d0c81a41344cd46f141037b892e3a213ac6e65edc1679313f59823c08"
Q=("Q1","Q2","Q3","Q4")
AGE_LIMIT="2026-05-19T00:00:00Z"
FIRST_MIN="2017-01-01T00:00:00Z"
BUILD_SALT="kam-mature-2025-featured-period-v1"
MAX_BYTES=4_000_000
MAX_REQUESTS=260
NEEDED=12
HISTORICAL_HEADING=re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")
SOURCE_PATH=Path(__file__).resolve()


def locked_imports(args):
    import sys
    sys.path.insert(0,str(args.e195))
    import qualify_metadata as q
    import capture_logs as c
    return q,c


def original_saved_titles(args,q,c):
    import pyarrow.parquet as pq

    sizes={}
    union=set()
    # These are the two already acquired authorized old objects, never the new candidates.
    for src,expected,n in ((args.old_test,OLD_TEST,62),(args.e176/"old-payloads-private/wiki.parquet",OLD_VALID,60)):
        raw=src.read_bytes()
        c.need(c.digest(raw)==expected,"original-old-publisher-index-pin-mismatch")
        lines=pq.read_table(src,columns=["text"]).column("text").to_pylist()
        earlier=[]
        independent=[]
        for s in lines:
            m=HISTORICAL_HEADING.fullmatch(s)
            if m:
                earlier.append(q.fold(m.group(1)))
            t=s.strip()
            if t.startswith("= ") and t.endswith(" =") and "=" not in t[2:-2]:
                independent.append(q.fold(t[2:-2]))
        c.need(len(earlier)==n and earlier==independent,"different-old-Wiki-title-extractors-disagree")
        union.update(earlier)
        sizes[expected]=n
    return union,sizes


def old_scope(args,q,c):
    titles,ids,_,provenance=q.prior_sources(args)
    old,sizes=original_saved_titles(args,q,c)
    titles.update(old)
    run=q.read(args.e195/"source-qualification-v1/metadata-qualification.json",E195_PUB)
    first,events=q.replay_discovery(args.e195/"source-discovery-v1",E195_DISC)
    cohort_titles=set()
    cohort_ids=set()
    for values in events.values():
        for e in values["events"]:
            if isinstance(e["title"],str):
                cohort_titles.add(q.fold(e["title"]))
            for k in ("logpage","pageid"):
                if type(e[k]) is int and e[k]>0:
                    cohort_ids.add(e[k])
    for r in run["official_metadata_request_records"]:
        if r["phase"]!="shared-current-page-identity":
            continue
        file=args.e195/"source-qualification-v1/metadata-private"/f"response-{r['attempt']:03d}.json"
        obj=q.read(file,r["response_sha256"])
        for p in q.page_array(obj):
            if q.valid_page(p):
                cohort_ids.add(p["pageid"])
                cohort_titles.add(q.fold(p["title"]))
    ids.update(cohort_ids)
    titles.update(cohort_titles)
    return titles,ids,{**provenance,"old_publisher_heading_counts":sizes,
          "locked_E195_title_alias_keys":len(cohort_titles),"locked_E195_numeric_page_keys":len(cohort_ids),
          "old_complete_prepared_archive_title_scope_local":False}


def frame(args,q,c):
    rec=q.read(args.frame/"index-preflight.json",FRAME)
    c.need(rec["status"]=="promotion-metadata-frame-confirmed" and rec["exact_source_revision"]==OLDID,"featured frame scope changed")
    m=q.read(args.frame/"private-main-title-metadata.json",rec["private_main_title_list_sha256"])
    groups={Q[i//3]:[title for month in MONTHS[i:i+3] for title in m[month]] for i in range(0,12,3)}
    flat=[j for seq in groups.values() for j in seq]
    c.need([len(groups[k]) for k in Q]==[90,55,68,53] and len(flat)==len(set(flat))==266,"fixed editorial denominator differs")
    return groups


def create_map(api,groups,q,c):
    all_titles=sorted({title for values in groups.values() for title in values})
    out={}
    for batch in q.chunks(all_titles,24):
        obj=api.get("batch-canonical-title-and-current-revision",dict(prop="info|pageprops|revisions",
                   ppprop="wikibase_item",redirects="1",titles="|".join(batch),rvslots="main",rvprop=q.REV_FIELDS))
        pages={x["title"]:x for x in q.page_array(obj) if q.valid_page(x)}
        edges={r["from"]:r["to"] for key in ("normalized","converted","redirects") for r in obj["query"].get(key,())}
        for title in batch:
            lookup=title
            seen=set()
            while lookup in edges:
                if lookup in seen:
                    break
                seen.add(lookup)
                lookup=edges[lookup]
            if lookup in pages and lookup not in seen:
                out[title]=pages[lookup],seen|{lookup}
    return out


def rank(qu,p):
    return sha256("\x1f".join((BUILD_SALT,qu,str(p))).encode()).hexdigest()


def prefilter(groups,lookup,source,bins,q):
    prior_titles,prior_ids,_=source
    valid={k:[] for k in Q}
    ids=set()
    qids=set()
    for quarter in Q:
        work=[]
        for title in groups[quarter]:
            if title not in lookup:
                bins[quarter]["canonical_title_resolution_missing"]+=1
                continue
            page,aliases=lookup[title]
            p=page["pageid"]
            if {q.fold(a) for a in aliases}&prior_titles or p in prior_ids:
                bins[quarter]["prior_title_or_page_collision"]+=1
                continue
            subject=page.get("pageprops",{}).get("wikibase_item")
            work.append((rank(quarter,p),title,page,aliases,subject))
        for _,title,page,aliases,subject in sorted(work,key=lambda w:(w[0],w[1])):
            if page["pageid"] in ids or (subject is not None and subject in qids):
                bins[quarter]["cross_frame_page_or_subject_repeat"]+=1
                continue
            qids.add(subject) if subject is not None else None
            ids.add(page["pageid"])
            valid[quarter].append((page,aliases))
    return valid


def historical_root(api,p,q,c):
    result=api.get("one-page-two-earliest-historical-revisions",dict(prop="revisions",rvprop="ids|timestamp",
                  rvlimit="2",rvdir="newer",pageids=str(p)))
    pages=q.page_array(result,continue_ok=True)
    if len(pages)!=1 or pages[0].get("pageid")!=p:
        return "oldest_metadata_missing",None
    revisions=q.revisions(pages[0])
    if len(revisions)!=2 or not all(q.pinned_revision(x) for x in revisions):
        return "two_earliest_public_revisions_unavailable",None
    first,second=revisions
    if first["parentid"]!=0 or second["parentid"]!=first["revid"] or not q.negotiated_order(first,second):
        return "ancestral_public_history_unresolved",None
    if first["timestamp"]<FIRST_MIN:
        return "earliest_visible_root_before_2017",None
    if second["timestamp"]>AGE_LIMIT:
        return "historical_nonroot_less_than_180_days_before_cutoff",None
    return "historical_two_cutoff_pass",(first,second)


def cutoff(api,page,q):
    selected=q.revisions(page)
    if len(selected)!=1 or not q.pinned_revision(selected[0]) or selected[0]["timestamp"]>q.CUTOFF:
        selected=q.older_cutoff(api,page["pageid"])
    if not selected:
        return "cutoff_revision_missing",None
    r=selected[0]
    slot=r.get("slots",{}).get("main",{})
    size=slot.get("size")
    checksum=slot.get("sha1")
    if (not q.pinned_revision(r) or r["timestamp"]>q.CUTOFF or not isinstance(checksum,str)
            or re.fullmatch(r"[0-9a-f]{40}",checksum) is None or type(size) is not int
            or slot.get("contentmodel")!="wikitext" or any(x.get(k) for x in (r,slot) for k in ("sha1hidden","texthidden","suppressed"))):
        return "cutoff_value_authority_missing",None
    if not 12000<=size<=240000:
        return "cutoff_value_byte_band_failure",None
    return "cutoff_value_size_and_revision_pass",r


def metadata_size_and_age(api,pools,bins,q,c):
    remaining={k:list(v) for k,v in pools.items()}
    out={k:[] for k in Q}
    while any(len(out[k])<16 and remaining[k] for k in Q):
        for k in Q:
            if len(out[k])>=16 or not remaining[k]:
                continue
            page,aliases=remaining[k].pop(0)
            bins[k]["fixed_history_priority_probed"]+=1
            state,roots=historical_root(api,page["pageid"],q,c)
            bins[k][state]+=1
            if roots is None:
                continue
            state,last=cutoff(api,page,q)
            bins[k][state]+=1
            if last is not None and last["revid"]>=roots[1]["revid"] and last["timestamp"]>=roots[1]["timestamp"]:
                out[k].append((page,last,roots,aliases))
            elif last is not None:
                bins[k]["cutoff_incoherent_with_historical_nonroot"]+=1
    return out,remaining


def history_logs(api,title,roots,q):
    obj=api.get("one-page-identity-log-chain",dict(list="logevents",letitle=title,
                 leprop="ids|title|type|timestamp",ledir="newer",lelimit="100"))
    entries=obj["query"].get("logevents")
    if not isinstance(entries,list) or obj.get("continue"):
        return "public_log_footprint_incomplete"
    create=[]
    for row in entries:
        if (set(row)&{"user","userid","comment","parsedcomment","text","content","params"} or
                row.get("actionhidden") or row.get("suppressed")):
            return "public_log_footprint_ambiguous"
        if row.get("type") in {"delete","restore","move","import","merge","suppress"}:
            return "public_log_move_restore_or_import"
        if row.get("type")==row.get("action")=="create":
            create.append(row)
    if len(create)!=1 or create[0].get("timestamp","")[:10]!=roots[0]["timestamp"][:10]:
        return "earliest_root_and_editorial_creation_log_mismatch"
    return "current_title_history_visible_pass"


def family_and_parent(api,possible,prior,bins,q):
    prior_titles,prior_ids,_=prior
    format_c={k:[(None,page,last,None) for page,last,_,_ in rows] for k,rows in possible.items()}
    parents=q.parent_map(api,format_c)
    redirects=q.aliases_for(api,format_c)
    out={k:[] for k in Q}
    selected_titles=set()
    selected_ids=set()
    selected_qid=set()
    for k in Q:
        for page,last,roots,aliases in possible[k]:
            if len(out[k])>=NEEDED:
                break
            p=page["pageid"]
            parent=parents.get(last["parentid"])
            if parent is None or parent[0]!=p or not q.negotiated_order(parent[1],last):
                bins[k]["cutoff_same_page_parent_absent"]+=1
                continue
            inbound=redirects.get(p)
            if inbound is None:
                bins[k]["complete_visible_inbound_redirects_absent"]+=1
                continue
            aliases=aliases|{page["title"],*(a["title"] for a in inbound)}
            family_titles={q.fold(x) for x in aliases}
            family_ids={p,*(a["pageid"] for a in inbound)}
            qid=page.get("pageprops",{}).get("wikibase_item")
            if family_titles&(prior_titles|selected_titles) or family_ids&(prior_ids|selected_ids) or qid in selected_qid:
                bins[k]["full_visible_alias_or_subject_collision"]+=1
                continue
            status=history_logs(api,page["title"],roots,q)
            bins[k][status]+=1
            if status!="current_title_history_visible_pass":
                continue
            selected_titles.update(family_titles)
            selected_ids.update(family_ids)
            if qid is not None:
                selected_qid.add(qid)
            out[k].append({"current_page_id":p,"folded_title_family":sorted(family_titles),
                           "exact_revision":last,"recorded_historical_root":roots[0],"recorded_historical_nonroot":roots[1]})
    return out


def main(args):
    q,c=locked_imports(args)
    c.MAX_BYTES=MAX_BYTES
    c.MAX_ATTEMPTS=MAX_REQUESTS
    c.need((datetime.fromisoformat(q.CUTOFF.replace("Z","+00:00"))-timedelta(days=180)).strftime("%Y-%m-%dT%H:%M:%SZ")
           ==AGE_LIMIT,"180-day prior history boundary differs")
    fixed=frame(args,q,c)
    prior=old_scope(args,q,c)
    args.out.mkdir(mode=0o700)
    private=args.out/"metadata-private"
    private.mkdir(mode=0o700)
    api=c.Capture(private)
    bins={k:Counter() for k in Q}
    rejected=None
    pools,possible,left,identity=None,None,None,None
    try:
        mappings=create_map(api,fixed,q,c)
        pools=prefilter(fixed,mappings,prior,bins,q)
        if any(len(pools[k])<NEEDED for k in Q):
            rejected="prior-or-canonical-frame-capacity-stop"
        else:
            possible,left=metadata_size_and_age(api,pools,bins,q,c)
            if any(len(possible[k])<NEEDED for k in Q):
                rejected="metadata-age-and-cutoff-funnel-misses-quarter-floor"
            else:
                identity=family_and_parent(api,possible,prior,bins,q)
                rejected=("page-identity-history-still-below-floor" if any(len(v)<NEEDED for v in identity.values())
                          else "mature-local-metadata-passed-prepared-archive-footprint-pending")
    except c.Stop as e:
        rejected=str(e)
    candidate_path=None
    if identity is not None:
        name=private/"locally-qualified-private-candidates.json"
        data=c.serialize(identity)
        c.exclusive(name,data)
        candidate_path=c.digest(data)
    report={"study":"kam-mature-wikipedia-exact-history-census-v1","status":rejected,
            "full_source_gate_passed":False,"source_frame_revision":OLDID,"cutoff":q.CUTOFF,"known_history_floor":AGE_LIMIT,
            "prior_age_lower_bound":FIRST_MIN,"exact_cutoff_main_slot_size_bound":[12000,240000],
            "required_meta_components_each_quarter":NEEDED,"required_final_wikipedia_held_groups":24,
            "political_or_editorial_generalization_assessed":False,"prior_known_title_footprint":prior[-1],
            "corpus_entire_original_train_title_exclusion_pending":True,
            "post_canonical_and_known_prior_local_upper_bound":None if pools is None else {k:len(v) for k,v in pools.items()},
            "first_two_historical_and_cutoff_size_pass_by_quarter":None if possible is None else {k:len(v) for k,v in possible.items()},
            "unexamined_fixed_pool_counts":None if left is None else {k:len(v) for k,v in left.items()},
            "observable_complete_local_identity_count":None if identity is None else {k:len(v) for k,v in identity.items()},
            "locally_qualified_private_candidates_sha256":candidate_path,"metadata_funnel_by_quarter":{k:dict(v) for k,v in bins.items()},
            "network_attempts":api.attempts,"actual_metadata_bytes":api.bytes,
            "individual_request_receipts":api.records,"request_cap":MAX_REQUESTS,"metadata_cap_bytes":MAX_BYTES,
            "author_candidate_prose_body_accessed":0,"models_pg19_and_hpg_calls":0,
            "code_sha256":c.digest(SOURCE_PATH.read_bytes())}
    c.exclusive(args.out/"mature-metadata-identity.json",c.serialize(report))
    print(json.dumps({k:report[k] for k in ("status","post_canonical_and_known_prior_local_upper_bound",
        "first_two_historical_and_cutoff_size_pass_by_quarter","observable_complete_local_identity_count","network_attempts",
        "actual_metadata_bytes","metadata_funnel_by_quarter")},sort_keys=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for f in ("frame","e195","prior-e158","e176","wikitext-index","old-test","out"):
        p.add_argument("--"+f,required=True,type=Path)
    main(p.parse_args())
