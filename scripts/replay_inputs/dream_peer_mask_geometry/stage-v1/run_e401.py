"""Diagnose whether companion masks alone reproduce the DREAM bit differences."""
from argparse import ArgumentParser
from importlib import import_module
from math import isfinite
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
STUDY="kam-e401-dream-companion-geometry-v1"
E395="e088d8772924c9ebe1f1bdbb3235c6c6f2ce558139f33f17afd0699de5e02360"
E395_CELL="d50bd49b830819c699f001423f4b35ede55c1c91c683083a451ad6ce4d8d1937"
E384_CELL="8f5cfb38d2f8f7a8dda4a214b5677948a882c70d468bd7138c83456535e1e5a6"
GENERATED=(362,426,356,423,198,25,16533,451,750,956,931,587,1982,825,729)


def generated_like(batch,target):
    result=[]
    for slot,row in enumerate(batch):
        if slot==target:
            result.append(row)
            continue
        if len(row["tokens"])==0:
            raise ValueError("empty physical companion")
        fake=list(GENERATED[(slot*7+j*13)%len(GENERATED)] for j in range(len(row["tokens"])))
        if row["tokens"][0]==128000:
            fake[0]=128000
        result.append(dict(row,tokens=fake))
    return tuple(result)


def inspect(torch, reader, source, key, batch):
    width,rows,index=batch
    packed=reader.pack(rows,width)
    target=tuple(r[index].detach().cpu().clone() for r in packed)
    handles=[]
    states={}
    model=reader.model.model

    def save(label, hidden):
        if isinstance(hidden,tuple):
            hidden=hidden[0]
        if hidden.ndim!=3 or hidden.shape[:2]!=(len(rows),width):
            raise ValueError("target suboperation shape changed")
        if label in states:
            raise ValueError("duplicate target suboperation")
        states[label]=hidden[index,width-1].detach().cpu().clone()

    def output(label):
        return lambda _m,_x,y: save(label,y)

    def input_value(label):
        return lambda _m,x: save(label,x[0])

    try:
        for n,layer in enumerate(model.layers[:2],1):
            stem=f"{n:02d}-"
            chain=(('input-norm',layer.input_layernorm),('q-projection',layer.self_attn.q_proj),
                   ('k-projection',layer.self_attn.k_proj),('v-projection',layer.self_attn.v_proj),
                   ('attention-output',layer.self_attn.o_proj),('post-attention-norm',layer.post_attention_layernorm),
                   ('mlp-gate',layer.mlp.gate_proj),('mlp-up',layer.mlp.up_proj),('mlp-output',layer.mlp.down_proj),
                   ('decoder-layer-output',layer))
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(input_value(stem+'attention-context')))
            for name,module in chain:
                handles.append(module.register_forward_hook(output(stem+name)))
        hidden=reader.model_hidden(packed)
    finally:
        for hook in handles:
            hook.remove()
    save("last-hidden",hidden)
    indexes=torch.arange(len(rows),device="cuda")
    query=torch.full((len(rows),),width-1,device="cuda",dtype=torch.long)
    values=reader.project(hidden,indexes,query,reference=False)[index].index_select(-1,reader.letters).float().tolist()
    if len(values)!=3 or not all(map(isfinite,values)):
        raise ValueError("invalid target letter admission")
    return target,states,source.alignment(key[1],values)


def compare(torch, old, source, first, second):
    p,a,logits=first
    q,b,target=second
    old.need(all(old.bits(torch,x,y) for x,y in zip(p,q,strict=True)) and tuple(a)==tuple(b),
             "target coordinates or operation tapes differ")
    stage=next((name for name in a if not old.bits(torch,a[name],b[name])),None)
    difference=not source.exact_logits(logits,target)
    return stage or ("choice-head-only" if difference else "exact"),difference


def capture(torch, old, reader, source, key, placements, logged):
    width,pre,origin=placements["archived"]
    new_width,window,physical=placements["six"]
    old.need(width==new_width,"registered width changed")
    window_same=old.permute(window,physical,origin)
    cases={
        "original":(width,pre,origin),
        "window":(width,window,physical),
        "window-same-slot":(width,window_same,origin),
        "generated-original-geometry":(width,generated_like(pre,origin),origin),
        "generated-window-geometry":(width,generated_like(window_same,origin),origin),
    }
    observed={name:inspect(torch,reader,source,key,args) for name,args in cases.items()}
    old.need(source.exact_logits(observed["original"][2],logged["archived"]) and
             source.exact_logits(observed["window"][2],logged["six"]),
             "instrumented native companions missed prior score")
    pairs=(
        ("native-geometry","original","window-same-slot"),
        ("slot-only","window","window-same-slot"),
        ("content-original","original","generated-original-geometry"),
        ("content-window","window-same-slot","generated-window-geometry"),
        ("generated-geometry","generated-original-geometry","generated-window-geometry"),
    )
    found={name:compare(torch,old,source,observed[a],observed[b]) for name,a,b in pairs}
    if found["native-geometry"][1]:
        reproduced=not (found["content-original"][1] or found["content-window"][1])
        found["both_generated_reproduce_native_for_original_vs_window_difference"]=(
            "both-exact" if reproduced else "at-least-one-changed",not reproduced)
    return found


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("e395-stage","e395-terminal","e384-stage","e384-terminal","e361","e350","e346","e334","e314",
                "model","blind","source-qualification","old-results","policy","policy-source","reference-source","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    args=parser.parse_args()
    args.slot=0
    args.e384_terminal_sha256=E384_CELL
    root=args.e395_stage.resolve()
    sys.path.insert(0,str(root))
    old=import_module("run_e395")
    old.need(Path(old.__file__).resolve()==root/"run_e395.py","E395 module shadowed")
    base=args.e384_stage.resolve()
    sys.path.insert(0,str(base))
    source=import_module("run_e384")
    old.need(Path(source.__file__).resolve()==base/"run_e384.py","E384 module shadowed")
    source.ensure_stage(root,"E395_STAGE.sha256",E395)
    source.ensure_stage(base,"E384_STAGE.sha256",old.E384_STAGE)
    source.ensure_stage(HERE,"E401_STAGE.sha256",args.stage_sha256)
    parent=source.ensure_stage(args.e361,"E361_COMPUTE.sha256",source.E361_MANIFEST)
    c=source.checked_import(parent,"common_e361")
    gpu=source.checked_import(parent,"reader_e361")
    policy=source.checked_import(source.ensure_stage(args.policy_source,"E384_POLICY.sha256",old.E384_INT),"integer_stop_e384")
    ref=source.checked_import(source.ensure_stage(args.reference_source,"E371_STAGE.sha256",source.E371),"policy_e371")
    prior,_=c.read_doc(args.e395_terminal,2**16,E395_CELL)
    old.need(prior["registered_window_counts_reproduced"] is True and prior["targeted_cases"]=={"changed":52,"control":16},
             "E395 terminal not admitted")
    import torch

    old.capture_pairs=lambda th,reader,scope,key,placements,logged: capture(th,old,reader,scope,key,placements,logged)
    physical=old.run(args,torch,source,c,gpu,policy,ref)
    old.need(physical["registered_window_counts_reproduced"] and physical["targeted_cases"]==prior["targeted_cases"] and
             physical["new_window_counts"]==prior["new_window_counts"],"E395 counts not reproduced")
    matched=physical["diagnosis"]["changed"]["both_generated_reproduce_native_for_original_vs_window_difference"]
    natural_changes=physical["diagnosis"]["changed"]["native-geometry"]["score_changed"]
    n=matched["first_difference"].get("both-exact",0)
    clean=all(not rec["score_changed"] for rec in physical["diagnosis"]["control"].values())
    raw=c.encode(physical|{"study":STUDY,"E395_terminal_sha256":E395_CELL,"first_native_suboperation_replayed":True,
                           "generated_geometry_matched_native_diff_cases":n,"original_vs_window_native_changes":natural_changes,
                           "all_generated_agreement_controls_exact":clean,
                           "passes_geometry_signature":natural_changes>0 and 10*n>=9*natural_changes and clean})
    with args.output.open("xb") as f:
        f.write(raw)
    print(source.digest(raw))
