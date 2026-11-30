#!/usr/bin/env python3
"""Measure whether padded incremental projections reproduce prefill rounding."""

import argparse
from pathlib import Path

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, keyed, read

PROTOCOL = "kam-cached-projection-shape-v1"
LAYERS = (0, 8, 16, 24, 31)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PADDING = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def caps(width):
    return (*PADDING, width) if width > PADDING[-1] else tuple(p for p in PADDING if p<width)+(width,)


def capture(model, reference, prefix, rows, at):
    from eval_kam_qasper_open_answer import project

    captures, hooks = {}, []
    for layer_id in LAYERS:
        layer = model.model.layers[layer_id]
        for name in PROJECTIONS:
            layer_part = layer.self_attn if name in ("q_proj","k_proj","v_proj","o_proj") else layer.mlp
            operator = getattr(layer_part,name)
            key = f"{layer_id:02d}.{name}"

            def observe(module,args,output,*,handle=key):
                x, = args
                captures[handle]=(module,x[rows,at].clone(),output[rows,at].clone())

            hooks.append(operator.register_forward_hook(observe))
    try:
        with reference.installed():
            project(model,prefix,rows,at)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(captures)==len(LAYERS)*len(PROJECTIONS)
    return captures


def pad_probe(module, source, gold, positions, length):
    import torch

    target_offsets = positions.remainder(length)
    row = torch.arange(BATCH,device=source.device)
    bank = source.new_zeros(BATCH,length,source.size(-1))
    events_double = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(12)]

    def apply():
        bank[row,target_offsets]=source
        return module(bank)[row,target_offsets]

    replay = apply()
    delta = (replay.float()-gold.float()).abs()
    assert torch.isfinite(delta).all()
    maximum = float(delta.max())
    matches = (delta==0).all(dim=-1).tolist()
    for _ in range(4):
        apply()
    for start,stop in events_double:
        start.record()
        apply()
        stop.record()
    torch.cuda.synchronize()
    ordered = sorted(start.elapsed_time(stop)*1000 for start,stop in events_double)
    return {"row_match":matches,"max_abs":maximum,"median_gpu_us":(ordered[5]+ordered[6])/2}


def run(work,qasper,root,source,checkpoints,index):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention,batch_tokens,project
    from kam_answer_abstention_fit import RUNS,load_trained
    from kam_pretrained_adapters import mixed_precision

    lock = work/"qasper-cache-drift-manifest.json"
    spec = read(lock)
    assert spec["protocol"]=="kam-qasper-cache-stage-drift-v1"
    target = spec["targets"][index]
    device = torch.cuda.get_device_name()
    assert device==target["device"]
    material = qasper/"test.json"
    assert spec["qasper_manifest_sha256"]==digest(qasper/"manifest.json")
    assert spec["qasper_tokens_sha256"]==digest(material)
    lookup = {row["question_id"]:row for row in read(material)}
    cases = [lookup[i] for i in target["ids"]]
    assert all(row["input_sha256"]==keyed(row["ids"]) for row in cases)
    seed = target["seed"]
    with torch.inference_mode(),mixed_precision():
        _,model,stack,_,receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")),
                                              expected_device=device)
        assert receipt["adapter_sha256"]==read(qasper/"choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        attention = RaggedAttention(model)
        attention.mode = "tail-32"
        inputs,rows,cursor,lengths = batch_tokens(attention,cases)
        width = inputs.size(1)
        assert (width,list(lengths))==(target["width"],target["lengths"])
        active = torch.ones(BATCH,device="cuda",dtype=torch.bool)
        eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
        prefix = inputs.clone()
        with attention.installed():
            for step in range(target["offset"]):
                choice=project(model,prefix,rows,cursor+step-1).argmax(-1)
                active &= ~(choice[:,None]==eos).any(-1)
                prefix[rows,cursor+step] = torch.where(active,choice,0)
        positions = cursor+target["offset"]-1
        recorded = capture(model,attention,prefix,rows,positions)
        grid = caps(width)
        output = {key:{n:pad_probe(module,src,out,positions,n) for n in grid}
                  for key,(module,src,out) in recorded.items()}
        assert all(all(grid[strategy]["row_match"]) for grid in output.values() for strategy in (width,))
    write_json(work/f"projection-shape-{target['name']}.json", {
        "protocol":PROTOCOL,"device":device,"manifest_sha256":digest(lock),"source_sha256":digest(Path(__file__)),
        "target":target,"active":active.tolist(),"layers":LAYERS,"projections":PROJECTIONS,"grid":grid,
        "checks":output,"adapter_sha256":receipt["adapter_sha256"]})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("work","qasper","root","source","checkpoints"):
        cli.add_argument(name,type=Path)
    cli.add_argument("index",type=int)
    args=cli.parse_args()
    run(args.work,args.qasper,args.root,args.source,args.checkpoints,args.index)
