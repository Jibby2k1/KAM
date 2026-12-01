"""Recover E171's locked source locators and write a blinded, original-token wire."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest, sha256
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
PLAN=HERE/"protocol.json"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def checked(path,pin):
    assert digest(path)==pin
    return read(path)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()


def save(path,value):
    with path.open("xb") as f:
        f.write(canonical(value)+b"\n")
    path.chmod(0o600)
    return digest(path)


def original_source(path):
    spec=spec_from_file_location("e171_qualified_source",path)
    code=module_from_spec(spec)
    spec.loader.exec_module(code)
    return code


def select(args,config,old,prior,tok,lexical):
    dev,test=old.load_corpora(args,prior)
    assert not set(map(old.normalized,dev)).intersection(map(old.normalized,test))
    seen,eligible=set(),[]
    h=sha256()
    scope=config["roster_hash_domain"]
    for index,text in enumerate(dev):
        normal=old.normalized(text)
        if normal in seen:
            continue
        seen.add(normal)
        status, proof=old.scan(text,tok,prior,lexical)
        if status=="eligible":
            h.update(bytes.fromhex(proof["commitment"]))
            order=old.key(scope,config["selector_hash_label"],normal)
            eligible.append((order,index,text,proof))
    assert h.hexdigest()==config["qualified_roster_pair_commitment"]
    assert len(eligible)==len({row[0] for row in eligible})==config["expected_eligible_groups"]
    return sorted(eligible)[:config["rows"]]


def locate(text,proof,tok,backend,old,prior,lexical):
    """Recover the pair by its sealed hash, independently of candidate ranking."""
    data=old.origin(tok,text,lexical)
    assert data is not None
    context,tail,ids,target,offsets=data
    cut=len(ids)-prior["local_cutoff_width"]
    gold=lexical.supported_target(tail)
    assert gold
    words={x:context[x[0]:x[1]] for x in lexical.independent_spans(context)}
    locus,=[span for span,word in words.items() if lexical.norm(word)==gold]
    target_bounds=old.physical_span(locus,offsets)
    assert target_bounds is not None and lexical.match_status(locus,offsets,cut)=="distal"
    a,b=target_bounds
    width=b-a
    form=old.case_class(words[locus])
    distance=prior["old_distance_bucket"]
    bucket=(len(ids)-b)//distance
    assert form and width==proof["span_width"] and bucket==proof["old_distance_bucket"]
    pool=[]
    for span,word in words.items():
        if old.case_class(word)!=form or lexical.norm(word)==gold:
            continue
        candidate=old.physical_span(span,offsets)
        if candidate is None or lexical.match_status(span,offsets,cut)!="distal":
            continue
        s,e=candidate
        if e-s==width and (len(ids)-e)//distance==bucket and (e<=a or s>=b):
            pool.append((span,candidate))
    assert len(pool)==proof["matched_sham_geometry_options"]
    present={lexical.norm(w) for w in words.values()}|{gold}
    scope=prior["ordered_scope"]
    doc=old.key(scope,"row",old.normalized(text))
    recovered=[]
    for neutral in prior["replacement_vocabulary"]:
        if lexical.norm(neutral) in present:
            continue
        name=old.casing(neutral,form)
        payload=old.edit(tok,data,locus,target_bounds,name)
        if payload is None:
            continue
        for sham,sham_bounds in pool:
            identity=old.key(scope,doc,"pair",*target_bounds,*sham_bounds,*payload)
            if identity==proof["commitment"]:
                assert old.edit(tok,data,sham,sham_bounds,name)==payload
                recovered.append((sham,sham_bounds))
    (sham,sham_bounds),=recovered
    # Independent fast-tokenizer entry point and explicit Unicode regex offsets.
    raw=backend.encode(context)
    assert raw.ids==ids and list(raw.offsets)==list(offsets)
    assert backend.encode(text).ids==ids+target
    assert tok.decode(ids+target,clean_up_tokenization_spaces=False)==text
    assert old.physical_span(locus,raw.offsets)==target_bounds
    assert old.physical_span(sham,raw.offsets)==sham_bounds
    return (ids,target,context,offsets),(locus,target_bounds),(sham,sham_bounds)


def collateral(text,offsets,word,positions):
    start,stop=word
    extras={c for i in positions for c in range(*offsets[i]) if not(start<=c<stop)}
    return {"outside_lexeme_chars":len(extras),
            "outside_nonspace_chars":sum(not text[i].isspace() for i in extras),
            "outside_letter_chars":sum(text[i].isalpha() for i in extras)}


def geometry(config,context,target,a,b):
    width=len(context)+len(target)-1
    ceiling=config["width_ceilings"][bisect_left(config["width_ceilings"],width)]
    pad=ceiling-width
    n=len(context)
    assert len(a)==len(b) in (1,2) and not set(a)&set(b)
    assert (n-max(a)-1)//config["distance_bucket"] == (n-max(b)-1)//config["distance_bucket"]
    for mask in (a,b):
        assert mask==list(range(mask[0],mask[-1]+1))
        assert all(0<=key<n-config["last_local_context_tokens_unmasked"] for key in mask)
        # Build the complete left-padded physical key mask and invert it to check
        # the position tag, excluding genuine left padding from the inverse.
        valid=[False]*pad+[True]*width
        for key in mask:
            valid[pad+key]=False
        assert [j-pad for j in range(pad,ceiling) if not valid[j]]==mask
        assert all(valid[pad+n-1:]) and sum(valid)==width-len(mask)
    return width,ceiling


def build(args,config):
    from tokenizers import Tokenizer

    prior=checked(args.qualifier.parent/"protocol.json",config["source_qualification_protocol_sha256"])
    source=checked(args.qualification_receipt,config["source_qualification_receipt_sha256"])
    assert digest(args.qualifier)==config["source_qualification_source_sha256"]
    assert source["source_gate_passed"] and source["model_predictions_opened"]==0
    assert source["provisional_pair_commitment_sha256"]==config["qualified_roster_pair_commitment"]
    assert prior["old_distance_bucket"]==config["distance_bucket"]
    assert prior["local_cutoff_width"]==config["last_local_context_tokens_unmasked"]
    old=original_source(args.qualifier)
    lexical=old.load_e168(args.e168_source,prior)
    tok=old.get_tokenizer(args.tokenizer,args.e164_source_receipt)
    backend=Tokenizer.from_str(tok.backend_tokenizer.to_str())
    candidates=select(args,config,old,prior,tok,lexical)
    rows,allowlist,group_map=[],[],{}
    widths,targets,contexts,max_targets=Counter(),Counter(),Counter(),Counter()
    span_widths,assignments=Counter(),Counter()
    observations=[]
    extras={"target":Counter(),"sham":Counter()}
    for number,(order,source_group,text,proof) in enumerate(candidates):
        (context,target,surface,offsets),(gs,gp),(ss,sp)=locate(text,proof,tok,backend,old,prior,lexical)
        gold,sham=list(range(*gp)),list(range(*sp))
        flip=int(old.key(config["roster_hash_domain"],config["blind_assignment_label"],order),16)%2
        a,b=(sham,gold) if flip else (gold,sham)
        label="mask_b" if flip else "mask_a"
        width,ceiling=geometry(config,context,target,a,b)
        record={"id":number,"context":context,"target":target,"mask_a_key_positions":a,"mask_b_key_positions":b}
        rows.append(record)
        allowlist.append(sha256(canonical(record)).hexdigest())
        group_map[str(number)]={"group":source_group,"target_mode":label}
        widths[ceiling]+=1
        targets[len(target)]+=1
        contexts[len(context)]+=1
        max_targets[ceiling]=max(max_targets[ceiling],len(target))
        span_widths[len(gold)]+=1
        assignments[label]+=1
        observations.append(width)
        for name,who,token_positions in (("target",gs,gold),("sham",ss,sham)):
            extra=collateral(surface,offsets,who,token_positions)
            extras[name].update(extra)
            extras[name]["cases_with_nonspace_outside_lexeme"]+=int(extra["outside_nonspace_chars"]>0)
    groups=len({v["group"] for v in group_map.values()})
    assert len(rows)==len(allowlist)==groups==config["rows"] and min(contexts)>32
    args.out.mkdir(mode=0o700)
    inference=args.out/"inference"
    scorer=args.out/"scorer"
    for folder in (inference,scorer):
        folder.mkdir(mode=0o700)
    wire=save(inference/"private-held.json",rows)
    allow=save(inference/"private-allowlist.json",allowlist)
    truth=save(scorer/"private-groups.json",group_map)
    receipt={"study":config["study"],"rows":len(rows),"groups":groups,
             "grouping":"one first row per exact normalized passage, group identities private",
             "width_buckets":[{"ceiling":n,"rows":widths[n],"max_target_tokens":max_targets[n]} for n in sorted(widths)],
             "target_tokens":sum(t*k for t,k in targets.items()),"target_token_histogram":targets,
             "input_context_le_32":0,"input_context_gt_32":len(rows),
             "physical_inputs_min_median_max":[min(observations),median(observations),max(observations)],
             "held_wire_sha256":wire,"group_map_sha256":truth,"allowlist_sha256":allow,
             "stack_tokenizer_file_pins":read(args.e164_source_receipt)["stack_tokenizer_file_pins"],
             "normalized_overlap_E164_rows":source["normalized_overlap_development_rows"],
             "author_source_pin_sha256":source["source_pin_sha256"],
             "qualified_roster_pair_commitment":config["qualified_roster_pair_commitment"],
             "paired_selected_group_hashes_commitment":sha256("".join(r[0] for r in candidates).encode()).hexdigest(),
             "mask_span_width_counts":span_widths,"source_assignments_by_blinded_mode":assignments,
             "selected_key_collateral":extras,"exact_original_locators_recovered_by_prior_commitment":len(rows),
             "tokenizer_source_backend_roundtrip_exact":len(rows),
             "independent_absolute_padded_position_checks":2*len(rows),
             "private_scorer_role_separate":True,"carriers_tokens_preserved":True,
             "within_16_token_bucket_and_equal_width":True,"sham_semantic_irrelevance_independently_reviewed":False,
             "source_outcome_or_model_score_files_opened":0,"gpu_actions":0,
             "source_qualification_receipt_sha256":digest(args.qualification_receipt),
             "mask_protocol_sha256":digest(PLAN),"builder_sha256":digest(Path(__file__))}
    save(inference/"source-receipt.json",receipt)
    save(scorer/"source-receipt.json",receipt)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("qualifier","qualification-receipt","development","e164-test","tokenizer","e164-source-receipt","e168-source","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    build(parser.parse_args(),read(PLAN))
