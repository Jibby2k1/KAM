"""Count disjoint LAMBADA source geometry for E190 without creating a reader wire."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
E180_BUILDER = "1179027434afc5fb98726d68d81a08971c1bca0b56ed21b89b0fb8d449d94cf5"
E180_CONFIG = "d086e99966ac25ed078de701540f2c95d1fb4758243c0ceb58279999aac412b6"
E180_RECEIPT = "6a394d7caaa9590e703ba0341bff0370776d8a695157c33332824208dbc3ecda"


def pin(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream,"sha256").hexdigest()


def wider_region(row,e180,old,prior,lexical,locator,tok,raw,cfg,bin_width):
    index,text,normalized,proof=row
    order=old.key(cfg["domain"],cfg["group_selection_label"],normalized)
    (context,gold,surface,offsets),target,_=locator.locate(text,proof,tok,raw,old,prior,lexical)
    n=len(context)
    cutoff=n-cfg["recent_original_context_keys"]
    char_true,center=target
    start,stop=center
    size=stop-start
    area=e180.neighborhood(center,cfg)
    e180.require(len(gold)>0 and n+len(gold)-1<=cfg["physical_width_max"] and size in cfg["center_keys"] and
                 (n-stop)//16==proof["old_distance_bucket"],"Changed exact registered source")
    if not e180.within(area,cutoff):
        return "target_region_within_bounds_failed",None
    true_lexeme=surface[slice(*char_true)]
    casing=old.case_class(true_lexeme)
    true_norm=lexical.norm(true_lexeme)
    if locator.collateral(surface,offsets,char_true,range(start,stop))["outside_nonspace_chars"]:
        return "target_center_nonspace_collateral",None
    options=[]
    same_shape=0
    for char_span in lexical.independent_spans(surface):
        word=surface[slice(*char_span)]
        if lexical.norm(word)==true_norm or old.case_class(word)!=casing:
            continue
        span=old.physical_span(char_span,offsets)
        if span is None:
            continue
        lo,hi=span
        if hi-lo!=size or (n-hi)//bin_width!=(n-stop)//bin_width:
            continue
        if lexical.match_status(char_span,offsets,cutoff)!="distal":
            continue
        if locator.collateral(surface,offsets,char_span,range(lo,hi))["outside_nonspace_chars"]:
            continue
        same_shape+=1
        expanded=e180.neighborhood(span,cfg)
        if not e180.within(expanded,cutoff) or max(expanded[0],area[0])<min(expanded[1],area[1]):
            continue
        tie=old.key(cfg["domain"],cfg["sham_tiebreak_label"],order,*char_span,*span)
        options.append((abs(lo-start),tie,span))
    if not options:
        return ("same_bin_centers_but_no_disjoint_neighborhood" if same_shape else "no_clean_same_bin_lexical_candidate"),None
    separation,_,chosen=min(options)
    return "eligible",{"group":index,"order":order,"same_bin_w16":(n-chosen[1])//16==(n-stop)//16,
                        "old_distance_keys":n-stop,"separation":separation,"width":size,
                        "sham_center":list(range(*chosen))}


def run(args):
    from importlib.util import module_from_spec, spec_from_file_location
    from tokenizers import Tokenizer

    root=args.cache
    e180_root=root/"lambada_neighborhood_e180"
    builder=e180_root/"build_source.py"
    if pin(builder)!=E180_BUILDER:
        raise ValueError("Old E180 source builder changed")
    spec=spec_from_file_location("locked_e180",builder)
    e180=module_from_spec(spec)
    spec.loader.exec_module(e180)
    cfg=e180.checked(e180_root/"protocol.json",E180_CONFIG)
    p=cfg["inputs"]
    qual_dir=root/"lambada_dev_mention_effect_e171"
    one=root/"lambada_dev_mention_mask_e171"
    two=root/"lambada_distal_sufficiency_e177"
    l164=root/"lambada_context_v1"
    inp=Namespace(development=qual_dir/"author-development.parquet",e164_test=l164/"openai-test.jsonl",
                  e164_source_receipt=l164/"source-v1/source-receipt.json",
                  qualification_receipt=qual_dir/"source-feasibility-v1.json",e171_protocol=one/"protocol.json",
                  e171_receipt=one/"blinded-v1/inference/source-receipt.json",e171_groups=one/"blinded-v1/scorer/private-groups.json",
                  e177_protocol=two/"protocol.json",e177_receipt=two/"blinded-v2/inference/source-receipt.json",
                  e177_groups=two/"blinded-v2/scorer/private-groups.json")
    e180.require(pin(inp.development)==p["author_dev"] and pin(inp.e164_test)==p["e164_original_test"],
                 "Author archive changed")
    old=e180.load(qual_dir/"qualify.py",p["qualifier_code"],"sealed_e171_source_qualifier")
    loc=e180.load(one/"build_wire.py",p["e171_mask_builder_code"],"sealed_e171_mask_locator")
    lexical=e180.load(root/"lambada_lexical_occurrence_e168"/"classify_source.py",p["e168_lexical_code"],"sealed_e168_span_parser")
    prior=e180.checked(qual_dir/"protocol.json",p["qualifier_protocol"])
    tok=old.get_tokenizer(args.tokenizer,inp.e164_source_receipt)
    raw=Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    partition,_=e180.seal_prior(inp,cfg,old,prior,tok,lexical)
    report=e180.checked(e180_root/"source-v1/inference/source-receipt.json",E180_RECEIPT)
    original={}
    orig_counts=Counter()
    for row in partition:
        status,item=e180.match_region(row,old,prior,lexical,loc,tok,raw,cfg)
        orig_counts[status]+=1
        if item is not None:
            original[row[0]]=item
    chosen=sorted(original.values(),key=lambda item:item["order"])[:cfg["maximum_fresh_groups"]]
    commitment=sha256("".join(r["order"] for r in chosen).encode()).hexdigest()
    e180.require(len(chosen)==report["rows"]==256 and commitment==report["source_compound_digest"],
                 "Original E180 enrolled roster did not reproduce")
    known={v["group"] for v in chosen}
    remaining=[row for row in partition if row[0] not in known]
    narrow,wide=Counter(),Counter()
    wide_kept=[]
    verified_narrow=0
    for row in remaining:
        n,item=wider_region(row,e180,old,prior,lexical,loc,tok,raw,cfg,16)
        w,extra=wider_region(row,e180,old,prior,lexical,loc,tok,raw,cfg,32)
        narrow[n]+=1
        wide[w]+=1
        e180.require((n=="eligible")==(row[0] in original),"W16 source decision mismatch")
        if item is not None:
            e180.require(item["sham_center"]==original[row[0]]["sham_center"] and extra is not None,
                         "Nested wider matching excludes old candidate or changes prior W16")
            verified_narrow+=1
        if extra is not None:
            wide_kept.append(extra)
    total=len(remaining)
    at_most=total-narrow["target_region_within_bounds_failed"]-narrow["target_center_nonspace_collateral"]
    e180.require(total==190 and at_most==138 and verified_narrow==17 and
                 sum(narrow.values())==sum(wide.values())==total and len(wide_kept)<=at_most,
                 "Source cohort census differs")
    histogram=Counter(i["old_distance_keys"]//16 for i in wide_kept)
    sep=[i["separation"] for i in wide_kept]
    return {"study":"kam-e190-neighborhood-content-source-only-v1","unchanged_fresh_group_floor":192,
            "fresh_before_geometry":total,"maximum_retaining_real_neighborhood_requirement":at_most,
            "fresh_scope_qualified":False,"failed_before_any_model_materialization":True,
            "e180_original_census":dict(orig_counts),"e180_exact_256_group_commitment_replayed":True,
            "exact_W16_dispositions":dict(narrow),"nested_W32_dispositions":dict(wide),
            "W32_old_center_distance_by_original_W16_bin":dict(histogram),
            "W32_center_separation_min_max":[min(sep),max(sep)] if sep else None,
            "W32_same_original_bin_selected":sum(i["same_bin_w16"] for i in wide_kept),
            "registered_scope":"exact normalized passage group, no verified book identifiers",
            "source_payloads_downloaded":0,"reader_rows_written":0,"model_assets_or_outcomes_opened":0,
            "protocol_sha256":pin(HERE/"SOURCE_PROTOCOL.md"),"source_code_sha256":pin(Path(__file__)),
            "original_e180_source_sha256":E180_RECEIPT}


if __name__=="__main__":
    from json import dump

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--cache",required=True,type=Path)
    parser.add_argument("--tokenizer",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    result=run(args)
    with args.output.open("x") as output:
        dump(result,output,sort_keys=True,indent=2,allow_nan=False)
        output.write("\n")
