#!/usr/bin/env python3
"""Test Flash's valid-length argument on persistent token-major KV buffers."""

import argparse
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch

from audit_kam_natural_data import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json


PROTOCOL = "kam-static-flash-causal-prefix-v1"


def event_time(op):
    for _ in range(5):
        op()
    times = []
    for _ in range(9):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(16):
            op()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 16)
    return median(times)


@torch.inference_mode()
def audit(output, device=GPU):
    assert torch.cuda.get_device_name() == device
    torch.manual_seed(731957)
    flash = torch.ops.aten._flash_attention_forward.default
    assert "seqused_k" in str(flash._schema)
    b4, seed_results = 4, {}
    query_cu = torch.arange(b4 + 1, device="cuda",dtype=torch.int32)
    for width in (512,4096,8192):
        base = (width//2+1, width*5//8+7, width*7//8-3, width-24)
        physical_cu = query_cu * width
        q, keys, values = (torch.randn(shape,device="cuda",dtype=torch.bfloat16) for shape in (
            (b4,32,128), (b4,width,8,128), (b4,width,8,128)))
        equality = []
        for offset in (0,7,15,23):
            k, v = keys.clone(), values.clone()
            lengths = tuple(n + offset for n in base)
            indices = torch.cat([i*width + torch.arange(n,device="cuda") for i,n in enumerate(lengths)])
            packed_cu = torch.tensor([0,*accumulate(lengths)],device="cuda",dtype=torch.int32)
            used = torch.tensor(lengths,device="cuda",dtype=torch.int32)
            scale = 128**-.5

            def gathered():
                return flash(q,k.flatten(0,1).index_select(0,indices),v.flatten(0,1).index_select(0,indices),
                             query_cu,packed_cu,1,max(lengths),0.,True,False,scale=scale)[0]

            def static():
                return flash(q,k.flatten(0,1),v.flatten(0,1),query_cu,physical_cu,1,max(lengths),
                             0.,True,False,scale=scale,seqused_k=used)[0]

            reference, direct = gathered(), static()
            torch.testing.assert_close(direct,reference,atol=.002,rtol=.02)
            for row, length in enumerate(lengths):
                k[row,length:] = -100
                v[row,length:] = 100
            assert torch.equal(direct,static())
            equality.append({"offset":offset,"lengths":lengths,"bitwise_equal":torch.equal(direct,reference),
                "max_abs_error":float((direct.float()-reference.float()).abs().max()),"suffix_invariant":True})
        gathered_us = event_time(gathered)
        direct_us = event_time(static)
        bytes_materialized = sum(lengths) * k.size(-1) * k.size(-2) * k.element_size() * 2
        seed_results[str(width)] = {"checks":equality,"gathered_median_us":gathered_us,"static_median_us":direct_us,
            "pair_materialization_bytes_per_layer":bytes_materialized,"batch":b4}
    write_json(output,{"protocol":PROTOCOL,"device":device,"torch":str(torch.__version__),
        "source_sha256":digest(Path(__file__)),"measurements":seed_results,"passes":all(
            row["bitwise_equal"] for condition in seed_results.values() for row in condition["checks"])})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--device",default=GPU)
    args = cli.parse_args()
    audit(args.output,args.device)
