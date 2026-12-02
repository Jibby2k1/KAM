"""Generated isolated BF16 Q/K/V input and layout comparisons."""
from contextlib import nullcontext
from statistics import median

from common import require
from compact import build_compact, support_audit
from diagnose import differences, same_raw
from distal_geometry import build


LAYOUTS=("native64","compact40_actual","native64_scatter","shift64","compact40_scatter","wide64_prefix")
OPS=("q_proj","k_proj","v_proj")
PAIRS={
    "native_vs_actual_compact":("native64","compact40_actual"),
    "native_vs_native_position_zero_fill":("native64","native64_scatter"),
    "same_width_zero_fill_row_shift":("native64_scatter","shift64"),
    "compact_actual_vs_compact_position_zero_fill":("compact40_actual","compact40_scatter"),
    "width_only_same_flat_visible_index":("compact40_scatter","wide64_prefix"),
}
TIMING_ROUNDS=6
TIMING_REPS=8


def matrices(torch, masked_reader, compact_reader, rows, mode, pad, device, audit_direct):
    native=build(torch,rows,64,pad,device)
    compact=build_compact(torch,rows,pad,device,mode)
    support_audit(native,compact,rows,mode)
    core=masked_reader.model.model
    layer=core.layers[0]
    norm=layer.input_layernorm
    live=native.local_keys if mode=="local" else native.restored_keys[mode]
    require(tuple(native.ids.shape)==(4,64) and tuple(compact.ids.shape)==(4,40),"E186 physical width changed")
    native_at=live.flatten().nonzero().flatten()
    compact_at=compact.valid.flatten().nonzero().flatten()
    require(not bool(live[:,0].any()) and
            torch.equal(native.positions[live],compact.positions[compact.valid]),"Visible placement is invalid")
    require(torch.equal(native_at//64,compact_at//40),"Cross-shape retained source rows differ")

    def norm_input(batch):
        with torch.inference_mode(),masked_reader.precision():
            return norm(core.embed_tokens(batch.ids))

    x,y=norm_input(native),norm_input(compact)
    normalized=compare(torch,x.reshape(-1,x.shape[-1])[native_at],y.reshape(-1,y.shape[-1])[compact_at])
    common_mappings={"native64_scatter":(64,native_at),"shift64":(64,native_at-1),
                     "compact40_scatter":(40,compact_at),"wide64_prefix":(64,compact_at)}

    def prepare(which):
        w,at=common_mappings[which]
        hidden=x.shape[-1]
        out=x.new_zeros((4*w,hidden))
        out.index_copy_(0,at,x.reshape(-1,hidden).index_select(0,native_at))
        return out.view(4,w,hidden)

    layouts={"native64":(x,native_at),"compact40_actual":(y,compact_at)}
    layouts.update({name:(prepare(name),at) for name,(_,at) in common_mappings.items()})
    require(tuple(layouts)==LAYOUTS,"Unregistered input layout")
    audit={}
    if audit_direct:
        for name,reader,batch,case,tensor in (
            ("native64",masked_reader,native,mode,x),("compact40_actual",compact_reader,compact,"full",y)):
            captured=capture_original(reader,batch,case)
            result={"input_norm_raw_exact":same_raw(torch,tensor,captured.pop("input_norm"))}
            with torch.inference_mode(),reader.precision():
                for p in OPS:
                    z=getattr(layer.self_attn,p)(tensor)
                    result[p+"_raw_exact"]=same_raw(torch,z,captured[p])
            audit[name]=result
    def make_packers():
        return {name:(lambda n=name:prepare(n)) for name in common_mappings}
    require(torch.equal(layouts["compact40_scatter"][1],layouts["wide64_prefix"][1])
            and torch.equal(layouts["compact40_scatter"][0].flatten(0,1),
                            layouts["wide64_prefix"][0].flatten(0,1)[:160])
            and not bool(layouts["wide64_prefix"][0].flatten(0,1)[160:].any()),
            "Width-only synthetic control differs in retained flat input")
    return layouts, normalized, audit, make_packers()


def capture_original(reader,batch,mode):
    layer=reader.model.model.layers[0]
    values={}
    hooks=[]

    def after(name):
        def hook(_module,_args,out):
            require(name not in values,"Original first-layer hook ran twice")
            values[name]=out
        return hook

    try:
        hooks.append(layer.input_layernorm.register_forward_hook(after("input_norm")))
        for p in OPS:
            hooks.append(getattr(layer.self_attn,p).register_forward_hook(after(p)))
        reader.logits(batch,mode)
    finally:
        for hook in hooks:
            hook.remove()
    require(set(values)=={"input_norm",*OPS},"Original first-layer calls not located")
    return values


def compare(torch,a,b):
    return differences(torch,a.detach().contiguous().cpu(),b.detach().contiguous().cpu())


def selected(tensor,sites):
    return tensor.reshape(-1,tensor.shape[-1]).index_select(0,sites)


def stats(torch,outputs):
    return {p:compare(torch,outputs[a],outputs[b]) for p,(a,b) in PAIRS.items()}


def timed(torch,operations,context=nullcontext):
    """Alternate the exact paired routes across fixed CUDA event repetitions."""
    names=tuple(operations)
    samples={name:[] for name in names}
    with torch.inference_mode(),context():
        for fn in operations.values():
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        for turn in range(TIMING_ROUNDS):
            offset=turn%len(names)
            order=names[offset:]+names[:offset]
            events={}
            for n in order:
                begin=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(TIMING_REPS):
                    operations[n]()
                end.record()
                events[n]=begin,end
            torch.cuda.synchronize()
            for n,(a,b) in events.items():
                samples[n].append(1e3*a.elapsed_time(b)/TIMING_REPS)
    return {n:{"median_us":median(values),"min_us":min(values),"max_us":max(values),"event_intervals":len(values),
               "calls_per_interval":TIMING_REPS} for n,values in samples.items()}


def output_record(torch,project,input_by_name,context):
    results={}
    repeat={}
    dtype={}
    with torch.inference_mode(),context():
        for name,(x,idx) in input_by_name.items():
            a,b=project(x),project(x)
            dtype[name]=str(a.dtype)
            repeat[name]=same_raw(torch,a,b)
            results[name]=selected(a,idx)
    return results,repeat,dtype


def run_case(torch,masked,compact,rows,mode,pad,device,audit_direct,timing):
    layouts,inputs,original_matches,pack=matrices(torch,masked,compact,rows,mode,pad,device,audit_direct)
    layer=masked.model.model.layers[0].self_attn
    settings={name:{"shape":list(x.shape),"stride":list(x.stride()),"visible_rows":len(idx),
                    "dead_rows":x.shape[0]*x.shape[1]-len(idx)} for name,(x,idx) in layouts.items()}
    ref=selected(*layouts["native64"])
    require(all(same_raw(torch,ref,selected(*binding))
                for name,binding in layouts.items() if name!="compact40_actual"),
            "Arithmetic control received changed aligned visible input")
    full={}
    disabled=lambda:torch.autocast(device_type=device,enabled=False)
    with torch.inference_mode(),disabled():
        fp32={name:(x.float(),idx) for name,(x,idx) in layouts.items()}
    for opname in OPS:
        layer_op=getattr(layer,opname)
        stock,srep,sdtype=output_record(torch,layer_op,layouts,masked.precision)
        require(set(sdtype.values())=={"torch.bfloat16"},"Original stock projection was not BF16")
        with torch.inference_mode(),disabled():
            weights=layer_op.weight.detach().float()
            bias=layer_op.bias.detach().float() if layer_op.bias is not None else None
        def fp32_op(x):
            return torch.nn.functional.linear(x,weights,bias)
        unrounded,frep,fdtype=output_record(torch,fp32_op,fp32,disabled)
        require(set(fdtype.values())=={"torch.float32"},"Common precision matmul was not FP32")
        with torch.inference_mode(),disabled():
            rounded={name:x.to(torch.bfloat16) for name,x in unrounded.items()}
        full[opname]={"stock_bf16":stats(torch,stock),"fp32_before_round":stats(torch,unrounded),
                      "fp32_rounded_to_bf16":stats(torch,rounded),"stock_same_shape_repeats_exact":srep,
                      "fp32_same_shape_repeats_exact":frep,
                      "stock_vs_rounded_fp32_by_layout":{n:compare(torch,stock[n],rounded[n]) for n in LAYOUTS}}
        if timing:
            # Keep all casts and input preparation outside the independently timed operators.
            with torch.inference_mode(),disabled():
                round_inputs={n:fp32_op(inp) for n,(inp,_) in fp32.items()}
            full[opname]["cuda_timing_projection_only"]={
                "stock_bf16":timed(torch,{n:(lambda x=x:layer_op(x)) for n,(x,_) in layouts.items()},masked.precision),
                "fp32_precast":timed(torch,{n:(lambda x=x:fp32_op(x)) for n,(x,_) in fp32.items()},disabled),
                "round_bf16_only":timed(torch,{n:(lambda x=x:x.to(torch.bfloat16))
                                               for n,x in round_inputs.items()},disabled)}
    return {"layout_shape_and_stride":settings,"native_compact_input_norm":inputs,
            "exact_visible_input_across_common_input_controls":True,
            "exact_visible_input_across_every_layout":inputs["changed_raw_bits"]==0,
            "same_original_model_hook_call_parity":original_matches,
            "projection":full,"cuda_timing_pack_only":timed(torch,pack) if timing else None}
