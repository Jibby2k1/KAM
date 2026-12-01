"""Exercise the complete prefix runner on a tiny generated CPU model."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"stage-v1"))
from cache_geometry import padded,plan,save
from runner import Reader,compare,performance
import eval_kam_pretrained as old
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM


class Stack:
    def reset(self):
        pass
    def context(self,mask,use_cache):
        assert mask.dtype==torch.bool


def run():
    torch.set_num_threads(1)
    torch.manual_seed(77201)
    layout=LlamaConfig(num_hidden_layers=2,hidden_size=48,intermediate_size=64,num_attention_heads=6,
                      num_key_value_heads=3,vocab_size=2700)
    layout._attn_implementation="sdpa"
    with torch.inference_mode():
        net=LlamaForCausalLM(layout).to(torch.bfloat16).eval()
    reader=Reader.__new__(Reader)
    reader.model=net
    reader.stack=Stack()
    reader.tokenizer=SimpleNamespace(pad_token_id=0)
    reader.labels=[32,33]
    reader.n_layers=2
    reader.requested_checks=None
    reader.torch=torch
    reader.precision=nullcontext
    reader.pad=lambda rows,pad:padded(torch,rows,pad,"cpu")
    old.mixed_precision=nullcontext
    reader.next=old.next_logits
    result=reader.generated_check(plan())
    assert all(a["same_cut_raw_ab_bits_exact"] for a in result["generated_shapes"])
    a=np.array([[0,0],[1,2],[5,7],[6,6]],dtype=np.float32).view(np.uint32)
    b=np.array([[0,-0.],[1,2],[5,8],[6,6]],dtype=np.float32).view(np.uint32)
    d=compare(a,b)
    assert d["raw_different"]==2 and d["view_sign_or_tie_changes"]==d["pooled_sign_or_tie_changes"]==0
    cfg=plan()
    by={i:{r:[{"ns":80 if r=="shared" else 100,"peak_incremental_bytes":10}]*4 for r in cfg["routes"]}
        for i in range(4)}
    x=performance(by,cfg)["contrasts"]["shared_vs_recompute"]["synced_time"]
    assert abs(x["median_speed_or_memory_gain"]-.2)<1e-12 and min(x["paired_95pct_reduction"])>0
    save(BASE/"tiny-cpu-reader-fixture.json",{"scope":"generated random tiny CPU BF16 Llama only",
         "old_next_logits_called":True,"actual_rope_and_mask_checks":result,"mirror_ties_and_signed_zero_distinct":True,
         "paired_speed_aggregation_fixture":True,"gpu_invocations":0})


if __name__=="__main__":
    run()
