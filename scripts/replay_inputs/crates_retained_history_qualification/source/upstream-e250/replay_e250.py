"""Build sealed identity and inspect bounded metadata-only source receipts without network."""
from collections import Counter
from hashlib import sha256
import json

from oracle_e250 import (LOCK, Stop, alias, audit_windows, capture_agree, components, history_urls,
                         identity_queue, listing, need, owner_tokens, owner_url, panel_verdict,
                         panels, repo_key, stamp)


def commit(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def nominated_census(census):
    exact = identity_queue()
    need(set(census)=={label for _,label,_ in exact} and len(exact)==LOCK["max_identity_requests"],
         "incomplete-category-page-capture")
    candidates={}
    bad=set()
    skipped=Counter()
    seen_in_category={}
    for _,label,_ in exact:
        category=label.split(":",1)[0]
        seen=seen_in_category.setdefault(category,set())
        for name,url in listing(census[label]):
            try:
                k=alias(name)
            except Stop as err:
                skipped[str(err)]+=1
                continue
            need(k not in seen,"overlapping-category-page-ranks")
            seen.add(k)
            try:
                r=repo_key(url)
            except Stop as err:
                skipped[str(err)]+=1
                continue
            if k in candidates and candidates[k]!=(name,r):
                bad.add(k)
            candidates[k]=(name,r)
    for k in bad:
        del candidates[k]
    return candidates,{"census_exclusions":dict(skipped),"ambiguous_aliases":len(bad),"candidate_names":len(candidates)}


def freeze_roster(census, owners):
    candidates,tally=nominated_census(census)
    expected={name for name,_ in candidates.values()}
    need(set(owners)==expected,"incomplete-owner-capture")
    identity=[]
    bad=Counter()
    for key,(name,(host,project)) in sorted(candidates.items()):
        try:
            typed=owner_tokens(owners[name])
        except Stop as err:
            bad[str(err)]+=1
            continue
        identity.append({"name":name,"repository":"https://github.com/"+host+"/"+project, "owners":typed})
    all_groups=components(identity)
    try:
        selected=panels(all_groups)
    except Stop as err:
        return {"status":"identity-floor-stop","reason":str(err),"tally":tally,"owner_exclusions":dict(bad),
                "identity_components":len(all_groups),"reservation_components":sum(g["reserved"] for g in all_groups)}
    planned={}
    for label,groups in selected.items():
        planned[label]=[]
        for g in groups:
            name=g["representative"]
            api,index=history_urls(name)
            planned[label].append({**g,"before_owner_tokens":sorted(owner_tokens(owners[name])),
                  "expected_repository":list(candidates[alias(name)][1]),"api_url":api,"index_url":index,
                  "owner_recheck_url":owner_url(name)})
    return {"status":"sealed-identity-plan","study":LOCK["study"],"all_groups":all_groups,"panels":planned,
            "tally":tally,"owner_exclusions":dict(bad),"identity_components":len(all_groups),
            "reservation_components":sum(g["reserved"] for g in all_groups),
            "census_sha256":{k:sha256(v).hexdigest() for k,v in sorted(census.items())},
            "owner_sha256":{k:sha256(v).hexdigest() for k,v in sorted(owners.items())}}


def all_bridge_affected(groups, tokens, label_by_name, reserved):
    reached=set()
    remaining=set(groups)
    while remaining:
        component={min(remaining)}
        ids=set(tokens[next(iter(component))])
        while True:
            nxt={n for n in remaining-component if tokens[n]&ids}
            if not nxt:
                break
            component |= nxt
            ids.update(*(tokens[n] for n in nxt))
        roles={label_by_name[n] for n in component if n in label_by_name}
        if len(roles)>1 or (roles and component&reserved):
            reached.update(component&set(label_by_name))
        remaining-=component
    return reached


def reflect(locked_roster, history_by_name, final_owners):
    need(locked_roster["status"]=="sealed-identity-plan" and locked_roster["study"]==LOCK["study"],
         "unsealed-identity-roster")
    roles={g["representative"]:role for role,group in locked_roster["panels"].items() for g in group}
    need(set(roles)==set(history_by_name)==set(final_owners),"partial-history-or-final-owner-enumeration")
    all_groups={g["representative"]:g for g in locked_roster["all_groups"]}
    group_tokens={name:set(g["tokens"]) for name,g in all_groups.items()}
    reserve={n for n,g in all_groups.items() if g["reserved"]}
    lo,hi=(stamp(LOCK[k]) for k in ("history_start","history_end"))
    successful={}
    failures=Counter()
    for group in locked_roster["panels"].values():
        for r in group:
            n=r["representative"]
            try:
                own=owner_tokens(final_owners[n])
                group_tokens[n] |= own
                need(sorted(own)==r["before_owner_tokens"],"ownership-changed")
                a,b=history_by_name[n]
                joined=capture_agree(n,a,b)
                need(list(joined[1])==r["expected_repository"],"snapshot-repository-changed")
                for event in joined[2]:
                    if lo <= event.api_ns <= hi:
                        ident,login,gh=event.publisher
                        group_tokens[n].update(("registry-user:"+str(ident),"registry-login:"+login))
                        if gh is not None:
                            group_tokens[n].add(gh)
                prior=set(LOCK["reserved_prior_family_keys"])
                if any(t.split(":",1)[1].replace("_","-") in prior for t in group_tokens[n]
                       if t.startswith("github-org:")):
                    reserve.add(n)
                successful[n]=audit_windows(joined)
            except (Stop,KeyError,TypeError) as err:
                failures[str(err) if isinstance(err,Stop) else "unrecognized-metadata-schema"] += 1
    bridges=all_bridge_affected(all_groups, group_tokens, roles, reserve)
    results={}
    for role in locked_roster["panels"]:
        assigned={n for n,r in roles.items() if r==role}
        cases=[successful[n] for n in sorted(assigned-bridges) if n in successful]
        out=panel_verdict(cases)
        out["assigned_components"]=len(assigned)
        out["qualified_components"]=len(cases)
        out["excluded_bridge_components"]=len(assigned&bridges)
        out["missing_dual_clock_earliest_histories"]=sum(not c["earliest_retained_dual_clock"] for c in cases)
        out["missing_old_clock_rows"]=sum(c["missing_old_clock_rows"] for c in cases)
        out["bounded_absent_stable_windows"]=sum(w["bounded_stable_absent"] for c in cases for w in c["windows"])
        out["audit_window_kinds"]=dict(Counter(w["kind"] for c in cases for w in c["windows"]))
        results[role]=out
    return {"scope":"captured-retained-crates-only","status":"qualified" if all(r["passed"] for r in results.values())
            else "source-floor-stop","panels":results,"history_typed_rejections":dict(failures),
            "roster_sha256":commit(locked_roster)}
