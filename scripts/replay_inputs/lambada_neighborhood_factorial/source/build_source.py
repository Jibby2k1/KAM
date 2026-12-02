"""Source-only E180 reconstruction, fresh region matching, and sealed blinded inputs."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest,sha256
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def require(cond,problem):
    if not cond:
        raise ValueError(problem)


def read(p):
    return json.loads(p.read_bytes())


def checked(p,sha):
    require(digest(p)==sha,"Previously sealed provider or source dependency changed")
    return read(p)


def load(p,sha,name):
    require(digest(p)==sha,"Previously sealed geometry code changed")
    spec=spec_from_file_location(name,p)
    require(spec is not None and spec.loader is not None,"Pinned source dependency unavailable")
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def write(p,x):
    with p.open("xb") as stream:
        stream.write(canonical(x)+b"\n")
    p.chmod(0o600)
    return digest(p)


def seal_prior(args,cfg,old,prior,tok,lexical):
    pins=cfg["inputs"]
    dev,test=old.load_corpora(args,prior)
    test_norm={old.normalized(t) for t in test}
    require(len(dev)==4869 and len(test)==5153 and not test_norm.intersection(map(old.normalized,dev)),
            "Locked exact normalized original E164 overlap changed")
    qual=checked(args.qualification_receipt,pins["qualifier_receipt"])
    require(qual["source_gate_passed"] and qual["model_predictions_opened"]==0 and
            qual["provisional_pair_commitment_sha256"]==pins["prior_pair_locator_stream"],
            "Original pre-model qualification commitment differs")
    old171=checked(args.e171_protocol,pins["e171_protocol"])
    old177=checked(args.e177_protocol,pins["e177_protocol"])
    before={}
    for name,count_key,phase,commit in (("e171","excluded_groups_e171",old171,"paired_selected_group_hashes_commitment"),
        ("e177","excluded_groups_e177",old177,"selected_normalized_group_commitment_sha256")):
        receipt=checked(getattr(args,name+"_receipt"),pins[name+"_receipt"])
        roles=checked(getattr(args,name+"_groups"),pins[name+"_groups"])
        require(receipt["rows"]==receipt["groups"]==cfg[count_key] and receipt["group_map_sha256"]==pins[name+"_groups"] and
                receipt["author_source_pin_sha256"]==pins["author_dev"] and
                receipt["normalized_overlap_E164_rows"]==0 and receipt["source_outcome_or_model_score_files_opened"]==0 and
                set(roles)=={str(i) for i in range(cfg[count_key])},
                "Original source exclusion custody differs")
        before[name]=(phase,receipt,roles,commit,cfg[count_key])
    seen=set()
    qualified=[]
    overall=sha256()
    for i,text in enumerate(dev):
        group=old.normalized(text)
        if group in seen:
            continue
        seen.add(group)
        status,proof=old.scan(text,tok,prior,lexical)
        if status=="eligible":
            overall.update(bytes.fromhex(proof["commitment"]))
            qualified.append((i,text,group,proof))
    require(len(qualified)==cfg["source_groups_qualified_prior"] and overall.hexdigest()==pins["prior_pair_locator_stream"],
            "Original exact pair locator roster did not reproduce")
    denied=set()
    for phase,receipt,roles,commit,n in before.values():
        keys=sorted((old.key(phase["roster_hash_domain"],phase["selector_hash_label"],row[2]),row[0])
                    for row in qualified if row[0] not in denied)
        selected=keys[:n]
        require([i for _,i in selected]==[roles[str(i)]["group"] for i in range(n)] and
                sha256("".join(s for s,_ in selected).encode()).hexdigest()==receipt[commit],
                "The previously evaluated source group list did not reproduce")
        denied.update(i for _,i in selected)
    fresh=[x for x in qualified if x[0] not in denied]
    require(len(seen)==4867 and len(denied)==768 and len(fresh)==cfg["fresh_groups_before_geometry"],
            "Exact original or reserved source group count changed")
    return fresh,len(seen)


def neighborhood(center,cfg):
    start,stop=center
    lo=start-cfg["adjacent_left_keys"]
    hi=stop+cfg["adjacent_right_keys"]
    return lo,hi


def within(span,cut):
    return 0<=span[0]<span[1]<=cut


def match_region(row,old,prior,lexical,locator,tok,raw,cfg):
    i,text,group,proof=row
    order=old.key(cfg["domain"],cfg["group_selection_label"],group)
    carrier,target,original_sham=locator.locate(text,proof,tok,raw,old,prior,lexical)
    context,gold,surface,offsets=carrier
    n=len(context)
    physical=n+len(gold)-1
    require(0<len(gold) and physical<=cfg["physical_width_max"],"Original model carrier over width")
    cutoff=n-cfg["recent_original_context_keys"]
    center_chars,center=target
    start,stop=center
    center_width=stop-start
    require(center_width in cfg["center_keys"],"Original target center cardinality differs")
    match_dist=(n-stop)//cfg["distance_bucket_width"]
    require(match_dist==proof["old_distance_bucket"],"Original target center distance commitment differs")
    target_area=neighborhood(center,cfg)
    if not within(target_area,cutoff):
        return "target_region_within_bounds_failed",None
    true_lexeme=surface[slice(*center_chars)]
    case=old.case_class(true_lexeme)
    true_norm=lexical.norm(true_lexeme)
    raw_center=list(range(start,stop))
    if locator.collateral(surface,offsets,center_chars,raw_center)["outside_nonspace_chars"]:
        return "target_center_nonspace_collateral",None
    candidate=[]
    same_shape=0
    for char_span in lexical.independent_spans(surface):
        word=surface[slice(*char_span)]
        if lexical.norm(word)==true_norm or old.case_class(word)!=case:
            continue
        token_span=old.physical_span(char_span,offsets)
        if token_span is None:
            continue
        lo,hi=token_span
        if hi-lo!=center_width or (n-hi)//cfg["distance_bucket_width"]!=match_dist:
            continue
        if lexical.match_status(char_span,offsets,cutoff)!="distal":
            continue
        if locator.collateral(surface,offsets,char_span,range(lo,hi))["outside_nonspace_chars"]:
            continue
        same_shape+=1
        expanded=neighborhood(token_span,cfg)
        if not within(expanded,cutoff) or (
                max(expanded[0],target_area[0])<min(expanded[1],target_area[1])):
            continue
        tie=old.key(cfg["domain"],cfg["sham_tiebreak_label"],order,*char_span,*token_span)
        candidate.append((abs(lo-start),tie,token_span,expanded))
    if not candidate:
        return ("same_bin_centers_but_no_disjoint_neighborhood" if same_shape else "no_clean_same_bin_lexical_candidate"),None
    separation,_,foil,foil_area=min(candidate)
    def surrounds(bounds,span):
        return [j for j in range(*bounds) if not span[0]<=j<span[1]]
    item={"group":i,"order":order,"context":context,"target":gold,
          "target_center":raw_center,"sham_center":list(range(*foil)),
          "target_neighbors":surrounds(target_area,center),"sham_neighbors":surrounds(foil_area,foil),
          "center_distance_bins":match_dist,"separation":separation,"target_width":center_width,
          "same_inherited_sham_center":foil==original_sham[1],"sham_choices":len(candidate)}
    return "eligible",item


def geometry(context,target,centers,neighbors,cfg):
    n=len(context)
    t=len(target)
    physical=n+t-1
    ceiling=cfg["context_widths"][bisect_left(cfg["context_widths"],physical)]
    older=n-cfg["recent_original_context_keys"]
    pad=ceiling-physical
    base=set(range(older,physical))
    require(older>0 and t>0 and len(centers)==len(neighbors)==2,"Missing two-by-two source arm choices")
    allocated=[]
    for center in centers:
        for around in neighbors:
            added=set(center)|set(around)
            require(not (set(center)&set(around)) and all(0<=p<older for p in added) and
                    len(around)==6 and len(added)==6+len(center),"Changed late/pad or unequal old key counts")
            allocated.append(added)
            visible=base|added
            for i in range(t):
                query=pad+n+i-1
                physical_keys={pad+k for k in visible if pad+k<=query}
                require(physical_keys==set(range(pad+older,query+1))|{pad+x for x in added} and
                        all(pad<=k<=query for k in physical_keys) and query in physical_keys,
                        "Causal prediction or previous teacher-forced subtokens not kept")
    require(len({tuple(sorted(x)) for x in allocated})==4 and len({len(x) for x in allocated})==1,
            "Equal-cardinality crossed arms are not four distinct source masks")
    return physical,ceiling


def build(args,cfg):
    from tokenizers import Tokenizer

    require(digest(args.development)==cfg["inputs"]["author_dev"] and digest(args.e164_test)==cfg["inputs"]["e164_original_test"],
            "Exact previous author development/E164 assets changed")
    before=cfg["inputs"]
    source=checked(args.e164_source_receipt,before["e164_receipt"])
    prior=checked(args.qualifier.parent/"protocol.json",before["qualifier_protocol"])
    old=load(args.qualifier,before["qualifier_code"],"sealed_e171_source_qualifier")
    loc=load(args.e171_builder,before["e171_mask_builder_code"],"sealed_e171_mask_locator")
    lexical=load(args.e168_source,before["e168_lexical_code"],"sealed_e168_span_parser")
    tok=old.get_tokenizer(args.tokenizer,args.e164_source_receipt)
    raw=Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    fresh,groups=seal_prior(args,cfg,old,prior,tok,lexical)
    counts=Counter()
    qualified=[]
    for row in fresh:
        disposition,entry=match_region(row,old,prior,lexical,loc,tok,raw,cfg)
        counts[disposition]+=1
        if entry is not None:
            qualified.append(entry)
    require(sum(counts.values())==len(fresh) and len(qualified)==counts["eligible"],"Incomplete fresh-source accounting")
    args.out.mkdir(mode=0o700)
    census={"study":cfg["study"],"source_gate_passed":len(qualified)>=cfg["minimum_fresh_groups"],
            "original_author_development_normalized_groups":groups,
            "qualified_groups_before_E171_and_E177_exclusion":cfg["source_groups_qualified_prior"],
            "remaining_fresh_groups_before_region_filters":len(fresh),"source_dispositions":dict(counts),
            "frozen_roster_floor":cfg["minimum_fresh_groups"],"frozen_roster_cap":cfg["maximum_fresh_groups"],
            "new_source_acquisitions":0,"model_outcomes_read":0,"HPG_calls":0,
            "old_normalization_group_overlap_E164_E171_E177":[0,0,0],
            "design_sha256":digest(HERE/"protocol.json"),"prose_protocol_sha256":digest(HERE/"PROTOCOL.md"),
            "builder_sha256":digest(Path(__file__))}
    census_pin=write(args.out/"source-census.json",census)
    if not census["source_gate_passed"]:
        print("Fixed E180 source capacity stop",len(qualified),cfg["minimum_fresh_groups"])
        return
    selected=sorted(qualified,key=lambda item:item["order"])[:cfg["maximum_fresh_groups"]]
    require(len({r["group"] for r in selected})==len(selected) and len({r["order"] for r in selected})==len(selected),
            "Distinct or blinded group commitment duplicates")
    inference=args.out/"inference"
    scorer=args.out/"scorer"
    for p in (inference,scorer):
        p.mkdir(mode=0o700)
    width_counts=Counter()
    max_targets=Counter()
    target_counts=Counter()
    distance=Counter()
    spans=Counter()
    separation=Counter()
    roles={}
    allowed=[]
    hashes=[]
    match_inherited=0
    sizes=[]
    for i,row in enumerate(selected):
        order=row["order"]
        blind1=int(old.key(cfg["domain"],cfg["center_blind_label"],order),16)%2
        blind2=int(old.key(cfg["domain"],cfg["neighbor_blind_label"],order),16)%2
        centers=[row["target_center"],row["sham_center"]]
        neighbors=[row["target_neighbors"],row["sham_neighbors"]]
        if blind1:
            centers=centers[::-1]
        if blind2:
            neighbors=neighbors[::-1]
        n,row_width=geometry(row["context"],row["target"],centers,neighbors,cfg)
        packet={"id":i,"context":row["context"],"target":row["target"],
                "center_a_key_positions":centers[0],"center_b_key_positions":centers[1],
                "neighbors_a_key_positions":neighbors[0],"neighbors_b_key_positions":neighbors[1]}
        allowed.append(packet)
        hashes.append(sha256(canonical(packet)).hexdigest())
        roles[str(i)]={"group":row["group"],"target_center":"b" if blind1 else "a",
                      "target_neighbors":"b" if blind2 else "a"}
        width_counts[row_width]+=1
        t=len(row["target"])
        target_counts[t]+=1
        max_targets[row_width]=max(max_targets[row_width],t)
        distance[row["center_distance_bins"]]+=1
        spans[row["target_width"]]+=1
        separation[row["separation"]]+=1
        sizes.append(n)
        match_inherited+=int(row["same_inherited_sham_center"])
    wire_sha=write(inference/"private-held.json",allowed)
    allowlist_sha=write(inference/"private-allowlist.json",hashes)
    side_sha=write(scorer/"private-groups.json",roles)
    receipt={"study":cfg["study"],"rows":len(allowed),"groups":len(roles),
             "source_gate_passed":True,"source_census_sha256":census_pin,
             "width_buckets":[{"ceiling":w,"rows":k,"max_target_tokens":max_targets[w]}
                              for w,k in sorted(width_counts.items())],
             "target_token_histogram":dict(target_counts),"target_tokens":sum(a*c for a,c in target_counts.items()),
             "input_context_le_32":0,"input_context_gt_32":len(allowed),
             "held_wire_sha256":wire_sha,"group_map_sha256":side_sha,"allowlist_sha256":allowlist_sha,
             "stack_tokenizer_file_pins":source["stack_tokenizer_file_pins"],
             "same_count_old_key_distinct_2x2_arms":True,"source_scope":"exact passage normalized disjointness",
             "source_overlap_E164_E171_E177":[0,0,0],"positions_carrier_preserved":True,
             "source_compound_digest":sha256("".join(r["order"] for r in selected).encode()).hexdigest(),
             "center_width_counts":dict(spans),"center_distance_bin_counts":dict(distance),
             "center_separation_keys_counts":dict(separation),"same_prior_locked_sham_count":match_inherited,
             "physical_width_min_median_max":[min(sizes),median(sizes),max(sizes)],
             "b8_batches_per_mode":sum((n+cfg["batch_size"]-1)//cfg["batch_size"] for n in width_counts.values()),
             "scorer_roles_separate":True,"semantic_irrelevance_of_sham_verified":False,
             "model_outcomes_read":0,"new_source_acquisitions":0,"HPG_calls":0,
             "design_sha256":digest(HERE/"protocol.json"),"builder_sha256":digest(Path(__file__))}
    write(inference/"source-receipt.json",receipt)
    write(scorer/"source-receipt.json",receipt)
    print("Fixed E180 source geometry qualified.",len(qualified),"groups,",len(allowed),"sealed.")


def args_for_cli():
    p=ArgumentParser(description=__doc__)
    for key in ("development","e164-test","e164-source-receipt","qualifier","qualification-receipt",
                "e168-source","e171-builder","e171-protocol","e171-receipt","e171-groups",
                "e177-protocol","e177-receipt","e177-groups","tokenizer","out"):
        p.add_argument("--"+key,required=True,type=Path)
    return p.parse_args()


if __name__=="__main__":
    build(args_for_cli(),read(HERE/"protocol.json"))
