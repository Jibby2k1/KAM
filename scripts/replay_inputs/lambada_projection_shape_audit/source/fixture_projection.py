"""Generated tiny Llama and independent coordinate/arithmetic checks for E192."""
from argparse import ArgumentParser
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import write
from compact import RESTRICTED
from diagnose import same_raw
from distal_geometry import Decoder
from generated_fixture import TinyCpuStack
from geometry import Decoder as CompactDecoder
from probe import full_fixture_rows
from projection import LAYOUTS, OPS, PAIRS, compare, matrices, run_case, selected
from run_projection import SEEDS


def run(path):
    torch.set_num_threads(1)
    torch.manual_seed(548167)
    config=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                       num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    config._attn_implementation="sdpa"
    model=LlamaForCausalLM(config).eval().bfloat16()
    precision=lambda:torch.autocast("cpu",dtype=torch.bfloat16)
    counts={"matched_model_hook_operations":0,"tested_math_patterns":0,
            "scalar_control_layout_values":0,"stock_exact_repeats":0,"common_exact_repeats":0}
    observed={}
    for arm in ("pretrained","kam","dot"):
        stack=TinyCpuStack(model,arm)
        stack.modules.bfloat16()
        masked=Decoder(torch,model,stack,precision)
        packed=CompactDecoder(torch,model,stack,precision)
        try:
            for seed in SEEDS:
                rows=full_fixture_rows(seed)
                for mode in RESTRICTED:
                    c=run_case(torch,masked,packed,rows,mode,0,"cpu",seed==SEEDS[0],False)
                    assert c["exact_visible_input_across_every_layout"] and c["cuda_timing_pack_only"] is None
                    for hook in c["same_original_model_hook_call_parity"].values():
                        assert all(hook.values())
                        counts["matched_model_hook_operations"]+=len(hook)
                    for p in OPS:
                        bundle=c["projection"][p]
                        assert set(bundle["stock_bf16"])==set(PAIRS)
                        assert all(bundle["stock_same_shape_repeats_exact"].values())
                        assert all(bundle["fp32_same_shape_repeats_exact"].values())
                        counts["stock_exact_repeats"]+=len(LAYOUTS)
                        counts["common_exact_repeats"]+=len(LAYOUTS)
                        counts["tested_math_patterns"]+=3*len(PAIRS)
                        for lane in ("stock_bf16","fp32_before_round","fp32_rounded_to_bf16"):
                            for label,value in bundle[lane].items():
                                x=observed.setdefault((p,lane,label),[0,0])
                                x[0]+=int(value["changed_raw_bits"]==0)
                                x[1]+=1
                    if arm=="pretrained":
                        data,_,_,_=matrices(torch,masked,packed,rows,mode,0,"cpu",False)
                        reference,ix=data["native64"]
                        flat=reference.flatten(0,1)
                        for name in ("native64_scatter","shift64","compact40_scatter","wide64_prefix"):
                            got,dest=data[name]
                            slow=torch.zeros_like(got.flatten(0,1))
                            for j,source in zip(dest.tolist(),ix.tolist(),strict=True):
                                slow[j]=flat[source]
                                counts["scalar_control_layout_values"]+=1
                            assert same_raw(torch,slow,got.flatten(0,1))
                        direct=selected(*data["native64_scatter"])
                        altered=direct.clone()
                        altered[0,0]+=1
                        assert compare(torch,direct,altered)["changed_numeric_coordinates"]==1
        finally:
            stack.close()
    print(write(path,{"passed":True,"generated_only":True,"projection_checks":counts,
                      "exact_pairs_by_stock_and_common_precision":{"|".join(k):v for k,v in observed.items()},
                      "negative_single_coordinate_control":True,"native_opened":False}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    run(parser.parse_args().output)
