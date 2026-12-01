"""Local fixture for the real tiny Llama and an independent causal adapter hook."""
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import HERE, checked, plan, require, validate_public, write
from geometry import Decoder, canary
from runner import generated_rows, projection


class HookStack:
    def __init__(self, model, with_dot):
        self.keys=None
        self.layers=[]
        if with_dot:
            self.layers=[layer.register_forward_hook(self.hook) for layer in model.model.layers]

    def reset(self):
        self.keys=None

    def context(self,mask,use_cache):
        assert mask.dtype==torch.bool and use_cache is False
        self.keys=mask

    def hook(self,_layer,_args,hidden):
        q=torch.arange(hidden.shape[1])
        access=(q[None,:]<=q[:,None])[None,:,:] & self.keys[:,None,:]
        values=access.to(hidden.dtype)
        mean=(values @ hidden)/values.sum(-1,keepdim=True).clamp_min(1)
        return hidden+.2*mean

    def close(self):
        for handle in self.layers:
            handle.remove()


def run():
    torch.manual_seed(640169)
    torch.set_num_threads(1)
    cfg=plan()
    source=checked(HERE/"source-receipt.json",cfg["source_receipt_sha256"])
    shapes=validate_public(source,cfg)
    assert sum(x["rows"] for x in shapes)==5153 and source["target_tokens"]==6494
    base=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    base._attn_implementation="sdpa"
    tiny=LlamaForCausalLM(base).eval()
    rows=generated_rows([(17,1),(32,3),(35,4),(53,2)],cfg["canary"]["seed"])
    audits={}
    for dot in (False,True):
        stack=HookStack(tiny,dot)
        try:
            decoder=Decoder(torch,tiny,stack,nullcontext)
            audits["cpu_tiny_dot_geometry" if dot else "cpu_tiny_base"]=canary(decoder,rows,64,0,"cpu",cfg["canary"])
        finally:
            stack.close()
    # Projected row batches round up per width for each model.
    synthetic={"fixture":{"load_s":1., "unload_s":2., "flush_s":3.,
               "seconds_by_shape_mode":{str(s["ceiling"]):{"full":[.1,.2],"local":[.3,.4]} for s in shapes},
               "peak":{"allocated_bytes":100,"reserved_bytes":200}}}
    expected=6+sum((s["rows"]+7)//8 for s in shapes)*(.2+.4)
    bound=projection(synthetic,100.,shapes,cfg["timing"],1)
    require(abs(bound["projected_all_in_s"]-(100+1.2*expected+120))<1e-9 and bound["go"], "Timing arithmetic differs")
    return {"generated_tiny_cpu":audits,"only_structural_source_receipt_opened":True,"gpu_invocations":0,
            "timing_io_and_bucket_round_up_fixture":True}


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print("Count-only generated fixture SHA-256",write(a.out,run()))
