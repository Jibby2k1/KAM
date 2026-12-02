"""Generated causal checks on actual tiny Llama plus original residual modules."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import plan, require, write
from distal_geometry import Decoder, MODES, build, valid_source_spans
from geometry import raw_equal
from grade import fixture as grade_fixture
from kam_pretrained_adapters import AdapterStack, ResidualAdapter
from legacy_runner import projection
from probe import audit, full_fixture_rows, timing_rows
from runner import setup_inputs, symmetric_modes, validate_distal_wire


class TinyCpuStack(AdapterStack):
    def __init__(self,model,arm):
        super().__init__(model,"pretrained")
        if arm=="pretrained":
            return
        self.active=True
        for index,layer in enumerate(model.model.layers):
            a=ResidualAdapter(model.config.hidden_size,arm,1+index)
            with torch.no_grad():
                a.up.weight.normal_(std=.013)
            self.modules.append(a)
            self.handles.append(layer.register_forward_hook(self.hook(a)))
        self.modules.eval()


def main(out):
    torch.manual_seed(761337)
    torch.set_num_threads(1)
    cfg=plan()
    assert setup_inputs(cfg)[0]["b8_batches_per_mode"]==33
    small=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                      num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    small._attn_implementation="sdpa"
    model=LlamaForCausalLM(small).eval()
    checks={}
    for arm in ("pretrained","kam","dot"):
        stack=TinyCpuStack(model,arm)
        try:
            reader=Decoder(torch,model,stack,nullcontext)
            checks[arm]=audit(reader,0,"cpu",cfg["canary"])
            if arm!="pretrained":
                test=build(torch,full_fixture_rows(cfg["canary"]["seed"]),64,0,"cpu")
                active=reader.logits(test,"full")
                stack.active=False
                inactive=reader.logits(test,"full")
                require(not raw_equal(torch,active,inactive),"The CPU probe failed to use the actual original hooks")
                stack.active=True
        finally:
            stack.close()

    shapes=[{"ceiling":64,"rows":9,"max_target_tokens":4},{"ceiling":96,"rows":17,"max_target_tokens":5}]
    demo={"load_s":1.,"unload_s":2.,"flush_s":3.,"peak":{"allocated":100,"reserved":200},
          "seconds_by_shape_mode":{
              str(s["ceiling"]):{m:[float(i+1),float(i+2)] for i,m in enumerate(MODES)}
              for s in shapes
          }}
    simulated={str(i):demo for i in range(7)}
    least=7*(6+sum((s["rows"]+7)//8 for s in shapes)*sum(range(2,8)))
    expected=100+1.2*least+120
    timing=projection(simulated,100,shapes,cfg["timing"],7)
    require(abs(timing["projected_all_in_s"]-expected)<1e-8 and
            timing["peak_observed_device_bytes"]==200 and timing["go"],"All-six path projection misstated")
    require(not projection(simulated,4000,shapes,cfg["timing"],7)["go"],"Oversize plan must stop before wire")
    require(all(set(symmetric_modes(i))==set(MODES) for i in range(len(MODES))) and
            {symmetric_modes(i)[0] for i in range(len(MODES))}==set(MODES),"Mode order fails cyclic balance")
    for width,target_count in ((64,7),(96,4),(128,2),(192,3),(256,1)):
        timed=timing_rows([(width+1-target_count,target_count)]*8,2)
        require(all(len(r["context"])+len(r["target"])-1==width and valid_source_spans(r) for r in timed),
                "Worst-width generated shape differs from original candidate fit")

    raw=full_fixture_rows(cfg["canary"]["seed"])
    receipt={"held_wire_sha256":"f"*64,"target_tokens":10,"target_token_histogram":{str(i):1 for i in (1,2,3,4)},
             "width_buckets":[{"ceiling":64,"rows":4,"max_target_tokens":4}]}
    got=validate_distal_wire(raw,receipt,{**cfg,"rows":4},160)
    require(got=={64:raw},"Exact byte-relative discrete key wire fixture changed")
    wrong=[dict(x) for x in raw]
    wrong[0]["center_a_key_positions"]=[len(raw[0]["context"])-32]
    try:
        validate_distal_wire(wrong,receipt,{**cfg,"rows":4},160)
    except ValueError:
        pass
    else:
        raise ValueError("Late context can be changed through an invalid source key mask")
    require(grade_fixture(cfg),"Generated role unblinding fixture failed")
    receipt={"all_modes_passed":True,"actual_tiny_llama_and_original_adapters":checks,
             "numeric_and_geometric_probes_complete":True,"paired_grade_fixture":True,
             "six_mode_projection_has_B8_accounting":True,"held_wire_or_role_map_opened":False,
             "native_outcomes_opened":False,"gpu_jobs":0}
    print("E180 generated only fixture SHA-256",write(out,receipt))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)
