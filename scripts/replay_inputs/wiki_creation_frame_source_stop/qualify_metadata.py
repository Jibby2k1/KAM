"""Bounded E195 official article identity qualification. Fetch no text fields."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import re
from unicodedata import normalize

from capture_logs import BASE, CLOCK, DAYS, MAX_ATTEMPTS, MAX_BYTES, SALT, Capture, Stop, digest, exclusive, need, serialize


E158_EXECUTION="12a27e07b818597399fa37ff73458e4e92b33659c29386ab11f6b6e93260219e"
E158_TRANSPORT="f3a3756c0881379a96be2a61fcc22ec85f08cf5f194618a8aabe5e9df728921a"
E158_VERIFY="af42a314104b7485fd83336f4e5e1470bd2be2f96ee9268af030196d5145a50d"
E176_CAPACITY="473212829d0b6d0ecc1a592c5beefb89a27e4b7587e4a417389b534fef1ebdb8"
WIKITEXT_INDEX="c83e3f814f01597447b3b4b5da86b50cc34471bb1a996a3725948ed6f8fef80b"
CUTOFF="2026-11-15T00:00:00Z"
MIN_BYTES=12_000
MAX_ARTICLE_BYTES=192_000
SHORTLIST=16
MIN_TOTAL=48
MIN_DAY=8
MIN_AFTER_ARCHIVE=24
REV_FIELDS="ids|timestamp|size|sha1|contentmodel|slotsize|slotsha1|roles"


def read(path,expected=None):
    raw=path.read_bytes()
    need(expected is None or digest(raw)==expected,"registered-metadata-pin-mismatch")
    return json.loads(raw)


def fold(title):
    return " ".join(normalize("NFKC",title.replace("_"," ")).casefold().split())


def rank(day,page,log):
    return digest("\x1f".join((SALT,day,str(page),str(log))).encode())


def chunks(seq,n):
    for a in range(0,len(seq),n):
        yield seq[a:a+n]


def prior_sources(args):
    e=args.prior_e158
    execution=read(e/"receipts/execution-lock.json",E158_EXECUTION)
    transport=read(e/"receipts/transport.json",E158_TRANSPORT)
    verified=read(e/"receipts/verified-run.json",E158_VERIFY)
    need(transport["official_metadata_transport_complete"] and verified["transport_complete"]
         and transport["execution_lock_sha256"]==E158_EXECUTION
         and verified["transport_receipt_sha256"]==E158_TRANSPORT,"old-cached-resolution-scope-changed")
    pins=execution["private_input_commitments_sha256"]
    inventory=read(e/"private/inventory.json",pins["inventory.json"])
    spelling=read(e/"private/prior-reservation-spellings.json",pins["prior-reservation-spellings.json"])
    old=read(e/"private/exact-cache.json",pins["exact-cache.json"])
    fresh=read(e/"private/captured-fresh-metadata.json",transport["fresh_capture_sha256"])
    prior_exact=set(inventory["reserved_title_requests"])
    candidate_exact=set(inventory["candidate_title_requests"])
    wanted=prior_exact|candidate_exact
    need(len(prior_exact)==len(spelling)==28977 and len(candidate_exact)==2681,"earlier-title-denominator-differs")
    title_set={fold(t) for t in wanted}
    title_set.update(fold(s) for variants in spelling.values() for s in variants)
    blocked_ids=set()
    resolved=set()
    for event in (*old,*fresh):
        if event["kind"]!="title":
            continue
        query=event["response"]["query"]
        routes={x["from"]:x["to"] for group in ("normalized","converted","redirects") for x in query.get(group,())}
        authority={p["title"]:p["pageid"] for p in query.get("pages",()) if valid_page(p)}
        literal=set(event.get("authorized_literal_inputs",event["inputs"]))
        need(literal.issubset(event["inputs"]),"old-cache-title-authority-mismatch")
        for source in literal&wanted:
            final=source
            seen=set()
            while final in routes and final not in seen:
                seen.add(final)
                final=routes[final]
            if final in authority and final not in seen:
                title_set.update(fold(x) for x in {*seen,final})
                blocked_ids.add(authority[final])
                resolved.add(source)
    need(len(resolved&prior_exact)==verified["independently_resolved_prior_titles"],
         "old-cache-prior-title-resolution-not-reproduced")
    local=read(args.e176/"old-v1/source-capacity.json",E176_CAPACITY)
    for phase in ("development","held"):
        pin=local["old_window_custody"]["wiki-"+phase]
        rows=read(args.e176/"old-v1"/(phase+"-private")/"wiki-lineage.json",pin["lineage_sha256"])
        need(len(rows)==pin["rows"],"old-wiki-role-count-differs")
        for row in rows:
            for key in ("member_doc_family","original_group"):
                label=row[key]
                need(label.startswith("article:"),"expected-old-Wiki-title-projection")
                title_set.add(fold(label.removeprefix("article:")))
    legacy=read(args.wikitext_index,WIKITEXT_INDEX)
    idx=set(legacy["article_heading_sha256"])
    need(legacy["rows"]==4358 and len(idx)==62,"old-full-Wiki-heading-index-differs")
    return title_set,blocked_ids,idx,{"e158_original_title_keys":len(prior_exact),
        "e158_candidate_title_keys_conservatively_excluded":len(candidate_exact),
        "e158_previously_resolved_prior_keys":len(resolved&prior_exact),
        "e158_unresolved_prior_keys_literal_match_only":len(prior_exact-resolved),
        "distinct_blocked_resolved_page_ids":len(blocked_ids),"full_Wiki_heading_commitments_read":len(idx),
        "e176_exact_wiki_role_families_authenticated":36,
        "primary_prior_source_refs":{"e158_execution_sha256":E158_EXECUTION,"e158_transport_sha256":E158_TRANSPORT,
         "e158_verifier_sha256":E158_VERIFY,"e176_capacity_sha256":E176_CAPACITY,"wikitext_index_sha256":WIKITEXT_INDEX}}


def valid_page(item):
    return item.get("ns")==0 and type(item.get("pageid")) is int and item["pageid"]>0 and not item.get("missing") and not item.get("invalid")


def page_array(envelope,continue_ok=False):
    need(continue_ok or not envelope.get("continue"),"incomplete-page-request")
    pages=envelope["query"].get("pages")
    need(isinstance(pages,list),"missing-official-page-list")
    return pages


def direct_pages(api,events):
    unique=sorted({e["logpage"] for row in events.values() for e in row["events"]
                 if type(e["logpage"]) is int and e["logpage"]>0})
    output={}
    for batch in chunks(unique,40):
        rows=page_array(api.get("shared-current-page-identity",dict(prop="info|pageprops",ppprop="wikibase_item",
                    pageids="|".join(map(str,batch)))))
        for row in rows:
            if valid_page(row):
                need(row["pageid"] in batch and row["pageid"] not in output,"authority-resolved-an-unrequested-page")
                output[row["pageid"]]=row
    return output


def fixed_roster(events,pages,bins):
    seen=set()
    result={}
    for d in DAYS:
        possible=[]
        for event in events[d]["events"]:
            p=event["logpage"]
            title=event["title"]
            row=pages.get(p)
            if row is None or type(title) is not str or not title.strip() or event["pageid"]!=p:
                bins[d]["missing_or_recreated_page"]+=1
                continue
            if row.get("redirect") or not isinstance(row.get("title"),str) or fold(row["title"])!=fold(title):
                bins[d]["renamed_or_redirect_current"]+=1
                continue
            if row.get("contentmodel")!="wikitext":
                bins[d]["different_current_content_model"]+=1
                continue
            if p in seen:
                bins[d]["duplicate_global_original_page"]+=1
                continue
            seen.add(p)
            possible.append((rank(d,p,event["logid"]),event,row))
        bins[d]["locally_current_original_candidates"]=len(possible)
        result[d]=sorted(possible,key=lambda a:a[0])[:SHORTLIST]
        bins[d]["shortlisted_fixed"]=len(result[d])
    return result


def revisions(row):
    authors=row.get("revisions")
    if not isinstance(authors,list) or not authors:
        return []
    for rev in authors:
        need(set(rev).isdisjoint({"comment","user","userid","content","*","parsedcomment"}) and
             all(set(x).isdisjoint({"content","*","text"}) for x in rev.get("slots",{}).values()),
             "unexpected-revision-source-body-fields")
    return authors


def pinned_revision(row):
    return type(row.get("revid")) is int and row["revid"]>0 and type(row.get("parentid")) is int and row["parentid"]>=0 and (
           isinstance(row.get("timestamp"),str) and CLOCK.fullmatch(row["timestamp"]))


def size_revision(rev):
    if not pinned_revision(rev):
        return "cutoff_identity_missing"
    if rev["timestamp"]>CUTOFF:
        return "cutoff_after_registered_clock"
    if rev.get("sha1hidden") or rev.get("texthidden") or rev.get("suppressed"):
        return "cutoff_hidden_revision"
    if set(rev.get("slots",{}))!={"main"}:
        return "cutoff_no_single_main_slot"
    slot=rev["slots"]["main"]
    if slot.get("contentmodel")!="wikitext" or slot.get("sha1hidden") or slot.get("texthidden"):
        return "cutoff_nonpublic_wikitext"
    checksum=slot.get("sha1")
    if not isinstance(checksum,str) or not re.fullmatch(r"[0-9a-f]{40}",checksum):
        return "cutoff_sha1_unavailable"
    size=slot.get("size")
    if type(size) is not int:
        return "cutoff_size_unavailable"
    if not MIN_BYTES<=size<=MAX_ARTICLE_BYTES:
        return "cutoff_below_size_floor" if size<MIN_BYTES else "cutoff_above_size_ceiling"
    return "cutoff_size_pass"


def batch_latest(api,shortlists):
    ids=sorted({p["pageid"] for options in shortlists.values() for _,_,p in options})
    output={}
    for batch in chunks(ids,32):
        pages=page_array(api.get("shared-current-revision-metadata",dict(prop="revisions",rvprop=REV_FIELDS,
                        rvslots="main",pageids="|".join(map(str,batch)))))
        for page in pages:
            if valid_page(page):
                got=revisions(page)
                if len(got)==1:
                    output[page["pageid"]]=got[0]
    return output


def older_cutoff(api,pid):
    obj=api.get("per-page-cutoff-revision",dict(prop="revisions",rvprop=REV_FIELDS,rvslots="main",
                                    rvlimit="2",rvdir="older",rvstart=CUTOFF,pageids=str(pid)))
    pages=page_array(obj,continue_ok=True)
    if len(pages)!=1 or not valid_page(pages[0]) or pages[0]["pageid"]!=pid:
        return []
    return revisions(pages[0])


def heading_hit(title,old_index):
    # Historical manifest stores exact raw heading SHA, not a canonical alias map.
    space=(""," ","\n","\n ","\r\n","\r\n ")
    return any(digest((a+"= "+title+" ="+b).encode()) in old_index for a in space for b in space)


def qualify_size(api,shortlists,bins,prior):
    title_set,prior_ids,old_index,_=prior
    fast=batch_latest(api,shortlists)
    result={}
    for day,items in shortlists.items():
        result[day]=[]
        for _,event,page in items:
            pid=page["pageid"]
            title=page["title"]
            if fold(title) in title_set or pid in prior_ids or heading_hit(title,old_index):
                bins[day]["excluded_before_cutoff_prior_title_or_page"]+=1
                continue
            latest=fast.get(pid)
            pair=[]
            if latest and pinned_revision(latest) and latest["timestamp"]<=CUTOFF:
                selected=latest
                bins[day]["batch_latest_already_at_or_before_cutoff"]+=1
            else:
                pair=older_cutoff(api,pid)
                selected=pair[0] if pair else {}
            bucket=size_revision(selected)
            bins[day][bucket]+=1
            if bucket=="cutoff_size_pass":
                result[day].append((event,page,selected,pair[1] if len(pair)>1 else None))
    return result


def optimistic_pass(candidates):
    counts=[len(candidates[d]) for d in DAYS]
    return all(n>=MIN_DAY for n in counts) and sum(counts)>=MIN_TOTAL


def earliest_root(api,pid):
    result=api.get("per-page-earliest-visible-revision",dict(prop="revisions",rvprop="ids|timestamp",
                                     rvlimit="1",rvdir="newer",pageids=str(pid)))
    pages=page_array(result,continue_ok=True)
    if len(pages)!=1 or not valid_page(pages[0]) or pages[0]["pageid"]!=pid:
        return {}
    rs=revisions(pages[0])
    return rs[0] if len(rs)==1 else {}


def parent_map(api,candidates):
    ids=sorted({v[2]["parentid"] for items in candidates.values() for v in items if v[2]["parentid"]>0})
    out={}
    for batch in chunks(ids,40):
        pages=page_array(api.get("shared-selected-parent-metadata",dict(prop="revisions",rvprop="ids|timestamp",
                              revids="|".join(map(str,batch)))))
        for page in pages:
            if not valid_page(page):
                continue
            for row in revisions(page):
                if pinned_revision(row):
                    need(row["revid"] in batch and row["revid"] not in out,"unexpected-parent-revision")
                    out[row["revid"]]=(page["pageid"],row)
    return out


def aliases_for(api,candidates):
    source_pages=sorted(row[1]["pageid"] for items in candidates.values() for row in items)
    out={}
    for batch in chunks(source_pages,16):
        reply=api.get("shared-current-inbound-redirects",dict(prop="redirects",rdnamespace="0",
                   rdprop="pageid|title",rdlimit="200",pageids="|".join(map(str,batch))))
        if reply.get("continue"):
            for p in batch:
                out[p]=None
            continue
        for page in page_array(reply):
            if valid_page(page):
                listed=page.get("redirects",[])
                out[page["pageid"]]=listed if all(valid_page({**x,"ns":x.get("ns",0)}) and
                              isinstance(x.get("title"),str) for x in listed) else None
    return out


def uninterrupted_logs(api,title,origin):
    reply=api.get("per-page-visible-identity-event-chain",dict(list="logevents",letitle=title,
                               ledir="newer",lelimit="100",leprop="ids|title|type|timestamp"))
    entries=reply["query"].get("logevents")
    if not isinstance(entries,list) or reply.get("continue"):
        return "incomplete_visible_title_history"
    creates=[]
    for entry in entries:
        need(not any(k in entry for k in ("user","userid","comment","parsedcomment","text","content","params")),
             "unexpected-identification-log-extra-fields")
        if entry.get("actionhidden") or entry.get("suppressed"):
            return "visible_history_marks_uncertainty"
        kind=entry.get("type")
        if kind in {"move","merge","delete","import","suppress","restore"}:
            return "visible_move_merge_delete_import_or_restore"
        if kind=="create":
            creates.append(entry.get("logid"))
    if creates!=[origin]:
        return "origination_log_not_unique_and_exact"
    return "pass"


def obtain_identity(api,candidates,prior,bins):
    known_titles,known_ids,heading_hash,_=prior
    parent=parent_map(api,candidates)
    aliases=aliases_for(api,candidates)
    out={}
    for day,rows in candidates.items():
        out[day]=[]
        for event,page,selected,neighbor in rows:
            pid=page["pageid"]
            alias_list=aliases.get(pid)
            if alias_list is None:
                bins[day]["incomplete_current_inbound_redirects"]+=1
                continue
            names={page["title"],event["title"],*(x["title"] for x in alias_list)}
            ids={pid,*(x["pageid"] for x in alias_list)}
            if any(fold(x) in known_titles or heading_hit(x,heading_hash) for x in names) or ids&known_ids:
                bins[day]["known_prior_alias_or_page_family"]+=1
                continue
            root=earliest_root(api,pid)
            if not pinned_revision(root) or root["parentid"]!=0 or root["timestamp"][:10]!=day:
                bins[day]["earliest_public_root_not_origin_day"]+=1
                continue
            if selected["revid"]<root["revid"] or selected["timestamp"]<root["timestamp"]:
                bins[day]["cutoff_revision_before_public_root"]+=1
                continue
            parent_id=selected["parentid"]
            if parent_id==0:
                lineage=selected["revid"]==root["revid"]
            else:
                got=parent.get(parent_id)
                lineage=got is not None and got[0]==pid and negotiated_order(got[1],selected)
                if neighbor:
                    lineage=lineage and neighbor["revid"]==parent_id
            if not lineage:
                bins[day]["selected_parent_proof_missing_or_different_page"]+=1
                continue
            outcome=uninterrupted_logs(api,page["title"],event["logid"])
            bins[day]["visible_identity_"+outcome]+=1
            if outcome!="pass":
                continue
            bins[day]["exact_seconds_between_origin_log_and_earliest_match"]+=int(root["timestamp"]==event["timestamp"])
            q=page.get("pageprops",{}).get("wikibase_item")
            hints={("page",x) for x in ids}|{("title",fold(s)) for s in names}
            if isinstance(q,str) and re.fullmatch(r"Q[0-9]+",q):
                hints.add(("Wikidata-item",q))
            out[day].append({"keys":hints,"event":event,"revision":selected,"root":root,"page":pid,
                            "prior_canonical_aliases_compared":len(names)})
    return coalesce(out,bins)


def negotiated_order(older,newer):
    return (older["timestamp"],older["revid"])<(newer["timestamp"],newer["revid"]) and older["revid"]<newer["revid"]


def coalesce(records,bins):
    all_items=[(day,x) for day in DAYS for x in records[day]]
    heads=list(range(len(all_items)))
    claims={}
    def source(i):
        while heads[i]!=i:
            heads[i]=heads[heads[i]]
            i=heads[i]
        return i
    for i,(_,candidate) in enumerate(all_items):
        for label in candidate["keys"]:
            first=claims.setdefault(label,i)
            left,right=sorted((source(i),source(first)))
            heads[right]=left
    seen=set()
    retained={day:[] for day in DAYS}
    order=lambda j:rank(all_items[j][0],all_items[j][1]["page"],all_items[j][1]["event"]["logid"])
    for i in sorted(range(len(all_items)),key=order):
        day,entry=all_items[i]
        member=source(i)
        if member in seen:
            bins[day]["same_identity_connected_component"]+=1
            continue
        seen.add(member)
        retained[day].append(entry)
    return retained


def replay_discovery(location,receipt_pin):
    verified=read(location/"creation-counts.json",receipt_pin)
    need(verified["phase"]=="creation-log-prefix-audit" and verified["status"]=="complete"
         and verified["completed_log_strata"]==len(DAYS) and verified["metadata_only"],"required-log-census-incomplete")
    p=location/"metadata-private"
    for x in verified["capture_attempt_commitments"]:
        need(digest((p/f'response-{x["attempt"]:03d}.json').read_bytes())==x["response_sha256"],"old-log-capture-pin-differs")
    private=read(p/"creation-log-prefixes.json",verified["prefix_commitment_sha256"])
    need(set(private)==set(DAYS),"old-log-roster-days-differ")
    return verified,private


def main(args):
    from time import monotonic
    started=monotonic()
    old,events=replay_discovery(args.discovery,args.discovery_sha)
    args.out.mkdir(mode=0o700)
    safe_meta=args.out/"metadata-private"
    safe_meta.mkdir(mode=0o700)
    api=Capture(safe_meta,old["attempts"],old["response_bytes_read"])
    counts={d:Counter() for d in DAYS}
    stop=None
    prior,shortlists,optimistic,unknown,full=None,None,None,None,None
    try:
        prior=prior_sources(args)
        resolved=direct_pages(api,events)
        shortlists=fixed_roster(events,resolved,counts)
        if not optimistic_pass(shortlists):
            stop="fixed-shortlist-cannot-meet-registered-floors"
        else:
            possible=qualify_size(api,shortlists,counts,prior)
            optimistic={d:len(possible[d]) for d in DAYS}
            for d in DAYS:
                stated=counts[d]["excluded_before_cutoff_prior_title_or_page"]+sum(
                    v for k,v in counts[d].items() if k.startswith("cutoff_"))
                need(stated==len(shortlists[d]),"incomplete-size-funnel")
            uncertain={"cutoff_identity_missing","cutoff_after_registered_clock","cutoff_hidden_revision",
                       "cutoff_no_single_main_slot","cutoff_nonpublic_wikitext","cutoff_sha1_unavailable","cutoff_size_unavailable"}
            unknown={d:sum(counts[d][label] for label in uncertain) for d in DAYS}
            if not optimistic_pass(possible):
                provisional={d:[None]*(optimistic[d]+unknown[d]) for d in DAYS}
                stop=("known-size-and-identity-upper-bound-below-registered-floor" if not optimistic_pass(provisional)
                      else "unresolved-cutoff-metadata-blocks-qualification")
            else:
                full=obtain_identity(api,possible,prior,counts)
                # The archival title/family custody input is not provided to this local study.
                stop=("observable-identity-fails-registered-floor" if not optimistic_pass(full)
                      else "authenticated-earlier-archive-title-family-projection-still-required")
    except Stop as err:
        stop=str(err)
    report={"study":"E195-independent-prose-source-metadata-v1","status":stop,"source_gate_passed":False,
            "observed_days":list(DAYS),"minimum_total_metadata_qualified":MIN_TOTAL,"minimum_per_day":MIN_DAY,
            "corpus_outside_old_archives_minimum":MIN_AFTER_ARCHIVE,"finite_cutoff":CUTOFF,
            "publisher_endpoint":BASE,"reply_bodies_are_metadata_only":True,"public_roster_membership_exported":False,
            "article_or_python_source_body_reads":0,"pg19_reads":0,"hpg_calls":0,
            "network_attempts_total_including_discovery":api.attempts,
            "metadata_actual_bytes_including_discovery":api.bytes,
            "request_cap":MAX_ATTEMPTS,"byte_cap":MAX_BYTES,
            "timing_s_after_initial_log_pass":round(monotonic()-started,3),
            "cutoff_size_pass_by_day":optimistic,"cutoff_uncertain_by_day":unknown,
            "cutoff_size_even_if_uncertain_all_pass":None if optimistic is None else sum(optimistic[d]+unknown[d] for d in DAYS),
            "observable_identity_after_local_prior_by_day":None if full is None else {d:len(full[d]) for d in DAYS},
            "unknown_hidden_or_suppressed_move_chain_scope":True,"full_archival_exact_title_scope_completed":False,
            "old_source_index_provenance":None if prior is None else prior[-1],
            "count_funnel_by_day":{d:dict(counts[d]) for d in DAYS},
            "discovery_receipt_sha256":args.discovery_sha,
            "official_metadata_request_records":api.records,
            "qualifier_sha256":digest(Path(__file__).read_bytes())}
    exclusive(args.out/"metadata-qualification.json",serialize(report))
    print(json.dumps({"status":stop,"cutoff_size_pass":optimistic,"cutoff_unknown":unknown,
                      "attempts_total":api.attempts,"bytes_total":api.bytes,"counts":report["count_funnel_by_day"]},sort_keys=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for f in ("discovery","prior-e158","e176","wikitext-index","out"):
        p.add_argument("--"+f,required=True,type=Path)
    p.add_argument("--discovery-sha",required=True)
    main(p.parse_args())
