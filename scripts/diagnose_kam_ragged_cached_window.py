#!/usr/bin/env python3
"""Verify row-specific prefix masking on the deployed GPU arithmetic."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from audit_kam_natural_data import digest
from eval_kam_qasper_open_answer import BatchAttention
from kam_exact_sparse_readout import exact_sparse_read
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_ragged_cached_window import RaggedWindowCache


WIDTHS = (512,4096,8192)
PROTOCOL = "kam-ragged-cached-window-device-audit-v1"


@torch.inference_mode()
def audit(output, device=GPU):
    assert torch.cuda.get_device_name() == device
    torch.manual_seed(731869)
    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=32,_attn_implementation="sdpa",
        num_attention_heads=32,num_key_value_heads=8))
    module = SimpleNamespace(layer_idx=0,is_causal=True)
    cache = RaggedWindowCache(model)
    summary = {}
    for width in WIDTHS:
        cuts = (width//2+1,width*5//8+7,width*7//8-3,width-2)
        bounds = torch.tensor(cuts,device="cuda",dtype=torch.int32)
        sparse = [torch.randn((4,4,n,16),device="cuda",dtype=torch.bfloat16) for n in (1,width,width)]
        q,k,v = sparse
        actual = exact_sparse_read(q,k,v,causal=True,positions=bounds)
        expected = torch.cat([exact_sparse_read(q[i:i+1],k[i:i+1,:,:cut+1],v[i:i+1,:,:cut+1],causal=True)
                              for i,cut in enumerate(cuts)])
        assert torch.equal(actual,expected), (width,float((actual.float()-expected.float()).abs().max()))
        for i,cut in enumerate(cuts):
            k[i,:,cut+1:] = 100
            v[i,:,cut+1:] = 100
        assert torch.equal(actual,exact_sparse_read(q,k,v,causal=True,positions=bounds))

        dense = [torch.randn((4,n,h,128),device="cuda",dtype=torch.bfloat16) for n,h in ((1,32),(width,8),(width,8))]
        query, keys, values = dense
        next_keys, next_values = [torch.randn((4,8,1,128),device="cuda",dtype=torch.bfloat16) for _ in range(2)]
        positions = bounds.long()
        stops = tuple(cut+1 for cut in cuts)
        cache.reset(BatchAttention.build(stops,width),query.device)
        cache.cache[0] = keys.clone(),values.clone()
        cache.advance(positions,stops)
        raw = cache.forward(module,query.transpose(1,2),next_keys,next_values,None,scaling=128**-.5)[0]
        reference = []
        with sdpa_kernel(SDPBackend.MATH):
            for i,stop in enumerate(stops):
                key = torch.cat((keys[i:i+1,:stop-1].transpose(1,2),next_keys[i:i+1]),dim=-2).float()
                value = torch.cat((values[i:i+1,:stop-1].transpose(1,2),next_values[i:i+1]),dim=-2).float()
                reference.append(F.scaled_dot_product_attention(query[i:i+1].transpose(1,2).float(),key,value,
                                                                 enable_gqa=True).transpose(1,2).bfloat16())
        reference = torch.cat(reference)
        torch.testing.assert_close(raw,reference,atol=.012,rtol=.04)
        for i,stop in enumerate(stops):
            for x in cache.cache[0]:
                x[i,stop:] = 100
        replay = cache.forward(module,query.transpose(1,2),next_keys,next_values,None,scaling=128**-.5)[0]
        assert torch.equal(raw,replay)
        summary[width] = {"sparse_exact_values":actual.numel(),"dense_max_delta":float((raw.float()-reference.float()).abs().max()),
                          "masked_suffix_invariant":True,"valid_lengths":stops}
    write_json(output,{"protocol":PROTOCOL,"gpu":device,"torch":str(torch.__version__),"checks":summary,
        "runtime_sha256":{name:digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name,"kam_ragged_cached_window.py","kam_exact_sparse_readout.py")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default=GPU)
    args = parser.parse_args()
    audit(args.output,args.device)
