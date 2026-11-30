#!/usr/bin/env python3
"""Replay known cache decisions with smaller shape-matched projections and query groups."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, keyed, read

PROTOCOL = "kam-shape-matched-cache-targets-v1"
ARMS = ("uncached", "static", "padded-kv", "padded-projections", "padded-projections-and-attention")


@contextmanager
def pad_projection_rows(model, stack, cache, group, only_kv):
    modules = []
    for layer in model.model.layers:
        attn = layer.self_attn
        if only_kv:
            modules.extend((attn.k_proj,attn.v_proj))
        else:
            mlp = layer.mlp
            modules.extend((attn.q_proj,attn.k_proj,attn.v_proj,attn.o_proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj))
    if not only_kv:
        for adapter in stack.modules:
            modules.extend((adapter.down,adapter.qkv,adapter.query_in,adapter.query_out,adapter.out,adapter.up))
    originals = [(module,module.forward) for module in modules]
    allocated = {}

    def padded(module, forward):
        def apply(source):
            positions = cache.positions
            if positions is None:
                return forward(source)
            assert source.shape[:2] == (BATCH,1)
            if module not in allocated:
                allocated[module] = source.new_zeros(BATCH,group,source.size(-1))
            destination = allocated[module]
            slot = positions.remainder(group)
            destination[cache.rows,slot] = source[:,0]
            return forward(destination)[cache.rows,slot][:,None]
        return apply

    try:
        for module,forward in originals:
            module.forward = padded(module,forward)
        yield allocated
    finally:
        for module,forward in originals:
            module.forward = forward


def run(work,qasper,root,source,checkpoints,index,group):
    import torch

    from diagnose_kam_window_cache import trace
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, project
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import RaggedCachedAdapters, StaticRaggedWindowCache

    class FixedQueryCache(StaticRaggedWindowCache):
        fixed_queries = False

        def reset(self,plan,device):
            super().reset(plan,device)
            if self.fixed_queries:
                self.start = torch.tensor(plan.ends,device=device)-32
                self.padded_queries = torch.zeros((BATCH,32,32,128),device=device,dtype=torch.bfloat16)

        def read_prefix(self,q,keys,values,scaling):
            if not self.fixed_queries:
                return super().read_prefix(q,keys,values,scaling)
            _,qc,qm = self.plan.queries[self.mode]
            ki,kc,km = self.plan.keys
            assert q.size(0)==BATCH and self.padded_queries.shape[2:]==q.shape[1:] and self.padded_queries.dtype==q.dtype
            slot = self.positions-self.start
            self.padded_queries[self.rows,slot] = q
            bank_q = self.padded_queries.flatten(0,1)
            read = torch.ops.aten._flash_attention_forward.default(
                bank_q, keys.flatten(0,1).index_select(0,ki), values.flatten(0,1).index_select(0,ki),
                qc,kc,qm,km,0.,True,False,scale=scaling)[0]
            return read.view(BATCH,32,*q.shape[1:])[self.rows,slot]

    manifest = work/"qasper-cache-drift-manifest.json"
    spec = read(manifest)
    assert spec["protocol"]=="kam-qasper-cache-stage-drift-v1"
    target = spec["targets"][index]
    device = torch.cuda.get_device_name()
    assert device==target["device"] and group>1
    qasp_raw=qasper/"test.json"
    assert spec["qasper_manifest_sha256"]==digest(qasper/"manifest.json") and spec["qasper_tokens_sha256"]==digest(qasp_raw)
    found = {r["question_id"]:r for r in read(qasp_raw)}
    selected = [found[i] for i in target["ids"]]
    assert all(keyed(r["ids"])==r["input_sha256"] for r in selected)
    seed = target["seed"]
    with torch.inference_mode(), mixed_precision():
        _,model,stack,_,receipt=load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")),
                                            expected_device=device)
        assert receipt["adapter_sha256"]==read(qasper/"choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        reference,cache=RaggedAttention(model),FixedQueryCache(model)
        reference.mode="tail-32"
        data,indices,cursor,lengths=batch_tokens(reference,selected)
        width=data.size(1)
        assert (width,list(lengths))==(target["width"],target["lengths"])
        adapters=RaggedCachedAdapters(stack,width)
        eos=torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)

        def full(prefix,rows,positions,step):
            return project(model,prefix,rows,positions)

        def increment(prefix,rows,positions,step):
            if step==0:
                cache.reset(reference.plan,data.device)
                adapters.reset()
                return full(prefix,rows,positions,step)
            cache.advance(positions,tuple(n+step for n in lengths))
            adapters.advance(positions,rows)
            x=prefix[rows,positions][:,None]
            hidden=model.model(input_ids=x,position_ids=positions[:,None],use_cache=False).last_hidden_state[:,0]
            return unembed(model,hidden)

        def cached(arm):
            cache.fixed_queries = arm == "padded-projections-and-attention"
            active=arm!="static"
            pad=pad_projection_rows(model,stack,cache,group,arm=="padded-kv") if active else nullcontext()
            with cache.installed(),adapters.installed(),pad as buffers:
                first=increment(data,indices,cursor-1,0)
                warm=data.clone()
                warm[indices,cursor]=first.argmax(dim=-1)
                increment(warm,indices,cursor,1)
                del warm,first
                cache.cache.clear()
                adapters.cache.clear()
                if buffers is not None:
                    buffers.clear()
                if cache.fixed_queries:
                    del cache.padded_queries
                result=trace(increment,data,indices,cursor,eos,record_history=False,record_stop=True)
                cache.cache.clear()
                adapters.cache.clear()
                if cache.fixed_queries:
                    del cache.padded_queries
                return result

        with reference.installed():
            full(data,indices,cursor-1,0)
            parent=trace(full,data,indices,cursor,eos,record_history=False,record_stop=True)
        arms=ARMS[1:]
        rotated=arms[index%len(arms):]+arms[:index%len(arms)]
        all_runs={"uncached":parent}
        for arm in rotated:
            all_runs[arm]=cached(arm)
        report={}
        for arm,result in all_runs.items():
            same_return=((result["ids"]==parent["ids"]).all(dim=-1) & (result["counts"]==parent["counts"])).tolist()
            same_stop=(result["stop_tokens"]==parent["stop_tokens"]).tolist()
            report[arm]={"same_returned_tokens_and_length":same_return,"same_stop":same_stop,
                         "first_logits_bitwise":torch.equal(result["first_logits"],parent["first_logits"]),
                         "counts":result["counts"].tolist(),
                         **{k:result[k] for k in ("first_seconds","generation_seconds","peak_bytes")}}
    write_json(work/f"shape-matched-cache-{target['name']}.json", {
        "protocol":PROTOCOL,"target_digest":digest(manifest),"target":target,"seed":seed,
        "source_sha256":digest(Path(__file__)),"adapter_sha256":receipt["adapter_sha256"],
        "padding_rows_per_request":group,"results":report,"arm_order":("uncached",*rotated)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("work","qasper","root","source","checkpoints"):
        cli.add_argument(name,type=Path)
    cli.add_argument("index",type=int)
    cli.add_argument("--rows",type=int,default=4)
    args=cli.parse_args()
    run(args.work,args.qasper,args.root,args.source,args.checkpoints,args.index,args.rows)
