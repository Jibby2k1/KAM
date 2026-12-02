"""Generated tiny Llama and arithmetic replay for the compaction protocol."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import write
from compact import RESTRICTED, build_compact, support_audit
from distal_geometry import Decoder, build
from generated_fixture import TinyCpuStack
from geometry import Decoder as CompactDecoder, mask
from probe import full_fixture_rows
from run_compaction import generated, summarize_quality, summarize_time


def main(output):
    torch.set_num_threads(1)
    torch.manual_seed(548167)
    config=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                       num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    config._attn_implementation="sdpa"
    model=LlamaForCausalLM(config).eval()
    checked={}
    for arm in ("pretrained","kam","dot"):
        st=TinyCpuStack(model,arm)
        try:
            model_reader=Decoder(torch,model,st,nullcontext)
            packed_reader=CompactDecoder(torch,model,st,nullcontext)
            checked[arm]=generated(torch,model_reader,packed_reader,0,"cpu")
        finally:
            st.close()

    rows=full_fixture_rows(188123)
    selected=0
    for m in RESTRICTED:
        physical=build(torch,rows,64,0,"cpu")
        packed=build_compact(torch,rows,0,"cpu",m)
        support_audit(physical,packed,rows,m)
        assert packed.ids.shape==(4,40) and bool((~packed.valid).any())
        want=physical.local_keys if m=="local" else physical.restored_keys[m]
        a,b=mask(torch,want),mask(torch,packed.valid)
        for i in range(4):
            for p,q in zip(torch.where(want[i])[0].tolist(),torch.where(packed.valid[i])[0].tolist(),strict=True):
                assert torch.equal(a[i,0,p,want[i]],b[i,0,q,packed.valid[i]])
                selected+=int(a[i,0,p].sum())
    equal={i:((8., 0, 1),(8.,0,1)) for i in range(4)}
    result=summarize_quality(equal,4,8)
    assert result["practical_gate"] and result["mean_word_nll_delta"]==0 and result["compact"]["token_accuracy"]==.5
    drifts={i:((8., 1, 2),(9.,0,1)) for i in range(4)}
    assert not summarize_quality(drifts,4,8)["practical_gate"]
    raw=np.full((7,3,50,2),10.)
    raw[...,1]=8.
    time=summarize_time(raw)
    assert abs(time["median_paired_reduction"]-.2)<1e-15 and all(abs(x-.2)<1e-15 for x in time["conditional_95"])
    # Construct 50 group medians with a known alternating speed sign. All 21 arms share the exact same group draw.
    raw[...,1]=np.arange(50)+2.
    time=summarize_time(raw)
    assert abs(time["median_paired_reduction"]-(1-26.5/10))<1e-14 and time["conditional_95"][1]<0
    stamp={"all_pass":True,"score_or_native_wire_read":False,"actual_tiny_cpu_execution":checked,
           "ordered_visible_attention_pair_checks":selected,"paired_group_speed_and_nll_replay":True}
    print("E182 fixture SHA-256",write(output,stamp))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args().out)
