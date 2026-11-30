#!/usr/bin/env python3
"""Locate shape-dependent numerical drift on frozen QASPER cache replays."""

import argparse
from contextlib import contextmanager
from pathlib import Path

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, DECODE_CAP, keyed, read

PROTOCOL = "kam-qasper-cache-stage-drift-v1"
L4 = "NVIDIA L4"
RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def freeze(wide, l4_trace, l4_manifest, output):
    packets = sorted(wide.glob("verified-cache-rtx-731*.json"))
    assert len(packets) == 12
    wide_manifest = wide/"verified-cache-manifest.json"
    fixture = read(wide_manifest)
    gathered = []
    for packet in packets:
        row = read(packet)
        assert row["manifest_sha256"] == digest(wide_manifest)
        for batch in row["batches"]:
            assert batch["first_logits_exact"] and all(batch["verified_exact"])
            gathered.append((row["seed"], batch))
    divergent = sorted(((seed, b) for seed,b in gathered if b["first_mismatch_step"] is not None),
                       key=lambda x: (x[1]["first_mismatch_step"], x[0], x[1]["ids"]))
    assert len(divergent) == 5
    controls = [(seed, b) for seed,b in gathered if b["first_mismatch_step"] is None]
    targets = []
    for index, (seed, b) in enumerate(divergent[:2]):
        targets.append({"name": f"rtx-reject-{index}", "seed": seed, "ids": b["ids"], "width": b["width"],
                        "lengths": b["lengths"], "offset": b["first_mismatch_step"],"device": RTX,
                        "prior_rejected": True})
    first = targets[0]
    control_seed, control = min(controls, key=lambda x:(x[0] != first["seed"], abs(x[1]["width"]-first["width"]), x[1]["ids"]))
    targets.append({"name":"rtx-accepted","seed":control_seed,"ids":control["ids"],"width":control["width"],
                    "lengths":control["lengths"],"offset":first["offset"],"device":RTX,"prior_rejected":False})
    trace = read(l4_trace)
    assert digest(l4_manifest) == trace["manifest_sha256"] and trace["device"] == L4
    matches = sorted((step["offset"], i) for step in trace["steps"]
                     for i,(known, correct) in enumerate(zip(step["active"],step["top_one_matches"],strict=True))
                     if known and not correct)
    assert len(matches) == 1
    offset, row = matches[0]
    old = read(l4_manifest)
    assert old["qas_manifest_sha256"] == fixture["original_manifest_sha256"]
    assert old["test_packet_sha256"] == fixture["original_packet_sha256"]
    targets.append({"name":"l4-reject","seed":trace["seed"],"ids":trace["question_ids"],"width":trace["width"],
                    "lengths":trace["lengths"],"offset":offset,"device":L4,"prior_rejected":True,
                    "prior_diverging_row":row})
    write_json(output, {"protocol":PROTOCOL,"targets":targets,
        "qasper_manifest_sha256":fixture["original_manifest_sha256"],
        "qasper_tokens_sha256":fixture["original_packet_sha256"],"wide_manifest_sha256":digest(wide_manifest),
        "l4_trace_sha256":digest(l4_trace),"wide_receipts_sha256":{p.stem:digest(p) for p in packets}})


class StageCapture:
    def __init__(self, rows, positions, teacher=None):
        self.rows = rows
        self.positions = positions
        self.teacher = teacher
        self.values = {}

    def record(self, key, value):
        tensor = value[0] if isinstance(value, tuple) else value
        assert tensor.ndim == 3 and tensor.size(0) == BATCH
        chosen = tensor[:, 0] if tensor.size(1) == 1 else tensor[self.rows, self.positions]
        assert key not in self.values
        self.values[key] = chosen.detach().clone()

    def outgoing(self, key):
        def capture(_module, _args, result):
            self.record(key, result)
        return capture

    def incoming(self, key):
        def capture(_module, args, kwargs):
            first = args[0] if args else kwargs.get("hidden_states")
            assert first is not None
            if self.teacher is None or key not in self.teacher:
                self.record(key, first)
                return None
            assert first.shape[1] == 1 and first.shape[-1] == self.teacher[key].shape[-1]
            forced = self.teacher[key][:,None]
            assert forced.dtype == first.dtype
            self.record(key, forced)
            if args:
                return (forced, *args[1:]), kwargs
            return args, kwargs | {"hidden_states": forced}
        return capture

    @contextmanager
    def installed(self, model):
        hooks = []
        try:
            for i, layer in enumerate(model.model.layers):
                prefix = f"{i:02d}."
                hooks.append(layer.register_forward_pre_hook(self.incoming(prefix+"layer.input"),with_kwargs=True))
                for name, module in (
                    ("input_norm",layer.input_layernorm),("q_proj",layer.self_attn.q_proj),
                    ("k_proj",layer.self_attn.k_proj),("v_proj",layer.self_attn.v_proj),
                    ("attn.proj",layer.self_attn.o_proj),("mlp.norm",layer.post_attention_layernorm),
                    ("mlp.gate",layer.mlp.gate_proj),("mlp.up",layer.mlp.up_proj),
                    ("mlp.down",layer.mlp.down_proj),("layer.output",layer)):
                    hooks.append(module.register_forward_hook(self.outgoing(prefix+name)))
                hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(
                    self.incoming(prefix+"attn.raw"),with_kwargs=True))
            hooks.append(model.model.norm.register_forward_hook(self.outgoing("final_norm")))
            yield self.values
        finally:
            for hook in reversed(hooks):
                hook.remove()


def profile(expected, observed, logits, actual, active):
    import torch

    assert list(expected) == list(observed)
    stages = {}
    primary = [None]*BATCH
    for key, source in expected.items():
        target = observed[key]
        assert source.shape == target.shape and source.dtype == target.dtype
        diff = (source.float()-target.float()).abs()
        changed = diff.count_nonzero(dim=-1).tolist()
        for row,count in enumerate(changed):
            if count and primary[row] is None:
                primary[row] = key
        stages[key] = {"dtype":str(source.dtype), "delta_count":changed,
                       "max_abs":diff.amax(dim=-1).tolist()}
    error = actual-logits
    assert torch.isfinite(error).all()
    lead = logits.topk(2,dim=-1).values
    trial = actual.topk(2,dim=-1).values
    return {"stages":stages,"first_stage_by_row":primary,"active":active.tolist(),
        "argmax_equal":(logits.argmax(dim=-1)==actual.argmax(dim=-1)).tolist(),
        "reference_argmax":logits.argmax(dim=-1).tolist(),"observed_argmax":actual.argmax(dim=-1).tolist(),
        "vocab_error_range":(error.amax(dim=-1)-error.amin(dim=-1)).tolist(),
        "vocab_max_abs":error.abs().amax(dim=-1).tolist(),
        "reference_margin":(lead[:,0]-lead[:,1]).tolist(),"observed_margin":(trial[:,0]-trial[:,1]).tolist()}


def readout_precision(model, reference, cached, ordinary_logits, cached_logits, active):
    import torch
    from torch.nn.functional import linear

    def lead(values):
        top = values.topk(2,dim=-1).values
        return top[:,0]-top[:,1]

    old_precision = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast("cuda",enabled=False):
            weights = model.lm_head.weight.float()
            bias = model.lm_head.bias
            bias = None if bias is None else bias.float()
            high = [linear(x.float(),weights,bias) for x in (reference,cached)]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_precision
    assert all(torch.isfinite(v).all() for v in high)
    low = (ordinary_logits,cached_logits)
    names = ("uncached", "cached")
    both = zip(names,low,high,strict=True)
    result, decisions = {}, {}
    for name,base,precise in both:
        top, exact = base.argmax(dim=-1),precise.argmax(dim=-1)
        use_precise = lead(base)<=.25
        rounded = torch.where(use_precise,exact,top)
        decisions[name] = (top,exact,rounded)
        result[name] = {"bf16_margin":lead(base).tolist(),"fp32_margin":lead(precise).tolist(),
            "bf16_top1":top.tolist(),"fp32_top1":exact.tolist(),"conditional_top1":rounded.tolist(),
            "conditional_uses_fp32":use_precise.tolist(),
            "bf16_top8_contains_fp32":(base.topk(8,dim=-1).indices==exact[:,None]).any(dim=-1).tolist(),
            "maximum_head_delta":(precise-base).abs().amax(dim=-1).tolist()}
    return {"cutoff_on_bf16_margin":.25,"active":active.tolist(),"readers":result,
        "paths_agree":{name:(u==c).tolist() for name,u,c in zip(
            ("bf16","fp32","conditional"),decisions["uncached"],decisions["cached"],strict=True)}}


def run(work, qasper, root, source, checkpoints, index, precision=False):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import RaggedCachedAdapters, StaticRaggedWindowCache

    manifest = work/"qasper-cache-drift-manifest.json"
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL
    target = spec["targets"][index]
    device = torch.cuda.get_device_name()
    assert target["device"] == device and 0 < target["offset"] < DECODE_CAP
    raw = qasper/"test.json"
    assert spec["qasper_tokens_sha256"] == digest(raw) and spec["qasper_manifest_sha256"] == digest(qasper/"manifest.json")
    material = {r["question_id"]:r for r in read(raw)}
    cases = [material[i] for i in target["ids"]]
    assert all(keyed(r["ids"]) == r["input_sha256"] for r in cases)
    with torch.inference_mode(),mixed_precision():
        seed = target["seed"]
        _, model, stack, _, receipt = load_trained(root,source,checkpoints,
            RUNS.index((seed,"answer_and_abstention")),expected_device=device)
        assert receipt["adapter_sha256"] == read(qasper/"choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        attention = RaggedAttention(model)
        attention.mode = "tail-32"
        cache = StaticRaggedWindowCache(model)
        data, indices, cursor, lengths = batch_tokens(attention,cases)
        width = data.size(1)
        assert width == target["width"] and list(lengths) == target["lengths"]
        adapters = RaggedCachedAdapters(stack,width)
        eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
        prefix = data.clone()
        active = torch.ones(BATCH,device="cuda",dtype=torch.bool)
        end = target["offset"]
        with attention.installed():
            for step in range(end):
                gold = project(model,prefix,indices,cursor+step-1).argmax(dim=-1)
                active &= ~(gold[:,None]==eos).any(dim=-1)
                prefix[indices,cursor+step] = torch.where(active,gold,0)
            at = cursor+end-1
            with StageCapture(indices,at).installed(model) as reference:
                logits = project(model,prefix,indices,at)

        def reset():
            cache.reset(attention.plan,data.device)
            adapters.reset()

        def one_token(step):
            current = cursor+step-1
            cache.advance(current,tuple(n+step for n in lengths))
            adapters.advance(current,indices)
            hidden = model.model(input_ids=prefix[indices,current][:,None],position_ids=current[:,None],
                                 use_cache=False).last_hidden_state[:,0]
            return unembed(model,hidden)

        probes = {}
        with cache.installed(),adapters.installed():
            reset()
            project(model,data,indices,cursor-1)
            for step in range(1,end):
                one_token(step)
            with StageCapture(indices,at).installed(model) as observed:
                actual = one_token(end)
            probes["ordinary_cached"] = profile(reference,observed,logits,actual,active)
            if precision:
                cache.cache.clear()
                adapters.cache.clear()
                precision_profile = readout_precision(
                    model,reference["final_norm"],observed["final_norm"],logits,actual,active)

            for which in ("refreshed_cache","refreshed_and_true_layer_inputs"):
                reset()
                refreshed = project(model,prefix,indices,at)
                assert torch.equal(logits,refreshed)
                exact_input = {key:x for key,x in reference.items() if key.endswith(".layer.input")}
                teach = exact_input if which == "refreshed_and_true_layer_inputs" else None
                with StageCapture(indices,at,teach).installed(model) as observed:
                    actual = one_token(end)
                probes[which] = profile(reference,observed,logits,actual,active)
        reproduced = any(keep and not equal for keep,equal in zip(
            probes["ordinary_cached"]["active"],probes["ordinary_cached"]["argmax_equal"],strict=True))
    stem = "qasper-cache-precision" if precision else "qasper-cache-drift"
    write_json(work/f"{stem}-{target['name']}.json", {
        "protocol":PROTOCOL,"manifest_sha256":digest(manifest),"source_sha256":digest(Path(__file__)),
        "adapter_sha256":receipt["adapter_sha256"],"target":target,"observed_argmax_disagreement":reproduced,
        "probes":probes,**({"readout_precision":precision_profile} if precision else {})})


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    for action, names in (("freeze",("wide","l4_trace","l4_manifest","output")),
                          ("run",("work","qasper","root","source","checkpoints"))):
        parser=sub.add_parser(action)
        for name in names:
            parser.add_argument(name,type=Path)
        if action=="run":
            parser.add_argument("index",type=int)
            parser.add_argument("--readout-precision",action="store_true")
    args=cli.parse_args()
    if args.action=="freeze":
        freeze(args.wide,args.l4_trace,args.l4_manifest,args.output)
    else:
        run(args.work,args.qasper,args.root,args.source,args.checkpoints,args.index,args.readout_precision)
