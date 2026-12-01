"""Independent tiny Llama with exact frozen LiveTokenAdapter mathematics."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import HERE, checked, plan, require, validate_public, write
from geometry import Decoder, build, raw_equal
from grade import fixture as grade_fixture
from kam_live_token_factorial import LiveTokenAdapter, fingerprint
from kam_pretrained_adapters import AdapterStack
from legacy_runner import generated_rows
from probe import audit
from runner import assignment_tag, conditions, gates


class TinyCpuStack(AdapterStack):
    """Use the original adapter equations and hooks. Skip only CUDA placement."""
    def __init__(self,model,arm):
        super().__init__(model,"pretrained")
        self.active=True
        for index,layer in enumerate(model.model.layers):
            a=LiveTokenAdapter(model.config.hidden_size,arm,1+index)
            with torch.no_grad():
                # Nonzero adapter paths avoid a false locality pass from zero initialization.
                a.up.weight.normal_(std=.015)
                a.query_out.weight.normal_(std=.012)
            self.modules.append(a)
            self.handles.append(layer.register_forward_hook(self.hook(a)))
        self.modules.eval()


def main(out):
    torch.manual_seed(640169)
    torch.set_num_threads(1)
    cfg=plan()
    source=checked(HERE/"source-receipt.json",cfg["source_receipt_sha256"])
    roster=checked(HERE/"selector-pins.json",cfg["historical_selector_pins_sha256"])
    conditions(cfg,source,roster)
    shapes=validate_public(source,cfg)
    require(source["target_tokens"]==6494 and len(shapes)==5,"Historical public carrier changed")
    setup=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                      num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    setup._attn_implementation="sdpa"
    tiny=LlamaForCausalLM(setup).eval()
    rows=generated_rows([(17,1),(32,3),(35,4),(53,2)],cfg["canary"]["seed"])
    proofs={}
    fingerprints=[]
    outputs=[]
    for arm in ("soft-linear","top4-linear"):
        torch.manual_seed(640170)
        stack=TinyCpuStack(tiny,arm)
        try:
            require(all(bool(a.sparse.item())==(arm=="top4-linear") and not bool(a.silu.item()) for a in stack.modules),
                    "Selector flags are incorrect at generated hooks")
            fingerprints.append(fingerprint(stack.modules.state_dict()))
            decoder=Decoder(torch,tiny,stack,nullcontext)
            proofs[arm]=audit(decoder,rows,0,"cpu",cfg["canary"])
            sample=build(torch,rows,64,0,"cpu")
            with_hooks=decoder.logits(sample,"full")
            stack.active=False
            no_hooks=decoder.logits(sample,"full")
            require(not raw_equal(torch,with_hooks,no_hooks),"Generated residual hooks did not affect outputs")
            outputs.append(with_hooks)
            stack.active=True
            require(proofs[arm]["local_passed"],"Tiny original live hooks fail exact fixed-position locality")
        finally:
            stack.close()
    require(len(set(fingerprints))==1 and not raw_equal(torch,*outputs),
            "Original soft vs hard operators did not differ under the same generated adapter parameters")

    fake={
        assignment_tag(a):{"load_s":1.,"unload_s":2.,"flush_s":3.,"generated":{"local_passed":True},
                           "seconds_by_shape_mode":{str(s["ceiling"]):{"full":[.01,.02],"local":[.03,.04]} for s in shapes},
                           "peak":{"allocated_bytes":100,"reserved_bytes":200}}
        for a in cfg["checkpoints"]
    }
    expected_per_checkpoint=6+sum((s["rows"]+7)//8 for s in shapes)*(.02+.04)
    admitted=gates(fake,100.,shapes,cfg)
    require(admitted["modes"]==["full","local"] and
            abs(admitted["joint_projection"]["projected_all_in_s"]-(100+1.2*6*expected_per_checkpoint+120))<1e-7,
            "Resource fixture changed whole B8 projection")
    first=next(iter(fake))
    fake[first]["generated"]["local_passed"]=False
    stopped=gates(fake,100.,shapes,cfg)
    require(stopped["go"] and stopped["modes"]==["full"] and stopped["joint_projection"] is None,
            "A single local canary failure did not disable local for both matched policies")
    require(not gates(fake,5000.,shapes,cfg)["go"],"Resource gate must stop before held")
    grade_fixture()
    result={"historical_checkpoint_pins_verified":len(roster["checkpoints"]),
            "actual_original_live_module_tiny_cpu":proofs,
            "identical_generated_adapters":True,"num_rounded_bucket_batches":sum((s["rows"]+7)//8 for s in shapes),
            "full_only_and_all_modes_admission_validated":True,"private_wire_or_results_opened":False,
            "gpu_invocations":0,"paired_summary_independent_normalization":True}
    print("E170 generated fixture SHA-256",write(out,result))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
