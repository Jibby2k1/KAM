"""Score a blinded row rotation with the verified native Georgia worker."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from tokenizers import Tokenizer

from check_rotation import OLD, TOKENIZER, CONF, rotate
from native_contract import canon, owner_dir, read_json, require, signed
import run_georgia as original

SOURCE="0f6a2a4e6f49d815adc7cf5c879bd8b9a1d1351577674651ea76ba95c1b31c03"
STUDY="kam-georgia-cube-position-native-v1"


def registered_cases(args):
    owner_dir(args.blind)
    original_stage=args.blind/"wire.private.json"
    wire=read_json(original_stage,OLD,private=True)
    ready=read_json(Path(__file__).resolve().with_name("row-rotation.safe.json"),SOURCE)
    require(ready["native_pair_geometry_checked"] and ready["old_wire_sha256"]==OLD
            and ready["owner_labels_opened"] is False and ready["model_forwards"]==0,
            "invalid source audit commitment for row rotations")
    token=args.model_root/"model"
    signed(token/"tokenizer.json",TOKENIZER,bytes_out=False)
    signed(token/"tokenizer_config.json",CONF,bytes_out=False)
    reconstructed=rotate(wire,Tokenizer.from_file(str(token/"tokenizer.json")),args.shift)
    pin=sha256(canon(reconstructed)).hexdigest()
    require(pin==ready["rotated_token_commitments"][args.shift],
            "the replayed rotation differs from the frozen source")
    validated=original.validate_georgia_wire(reconstructed)
    return original.propagation_wire.shard_cases(validated,args.shard),pin


def run(args):
    job=os.environ["SLURM_JOB_ID"]
    account=os.environ["SLURM_JOB_ACCOUNT"]
    require(job.isdigit() and account in {"joel.harley","uf-dsi"}
            and os.environ["SLURM_JOB_PARTITION"]=="hpg-rtx6000",
            "native crossover requires the fixed non-Bala allocation")
    require(os.environ["SLURM_ARRAY_TASK_ID"]==str(args.shard),"scheduler shard differs")
    native=original.propagation.load_native(args.native_helper)
    owner_dir(args.out)
    output=args.out/f"rotation-{args.shift}-shard-{args.shard}-{job}"
    require(not os.path.lexists(output),"position outcome already exists")
    cases,wire_pin=registered_cases(args)
    supports,widths=original.support_cases(cases)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    require(torch.cuda.is_available() and torch.cuda.device_count()==1
            and native.native_precision(torch)==native.REFERENCE_PRECISION,"original RTX BF16 runtime required")
    model=native.load_reader(native.admit_model(args.model_root))
    modules={layer:model.model.layers[layer-1] for layer in original.propagation.LAYERS}
    reader=original.propagation.NativeReader(
        model,native,device="cuda",max_calls=original.CORE+original.SUPPORT,max_heads=original.HEADS,
        mixed_precision=lambda:torch.autocast("cuda",dtype=torch.bfloat16))
    records,counts=[],Counter()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for case in cases:
            row,checks=original.run_case(case,reader,modules,hidden=original.propagation.HIDDEN,
                                         support=case.id in supports)
            records.append(row)
            counts.update(checks)
    require(len(records)==8 and reader.calls==original.CORE+original.SUPPORT and reader.heads==original.HEADS
            and all(counts[k]==v for k,v in original.FIDELITY.items())
            and all(0<=counts[f"zero_{r}_checks"]<=original.LANES_PER_SHARD for r in original.REGIONS),
            "native position repeat missed an exact stock or copy control")
    metadata={"phase":STUDY,"job_id":job,"array_job_id":os.environ["SLURM_ARRAY_JOB_ID"],
              "account":account,"shard_index":args.shard,"shift":args.shift,"audit_sha256":SOURCE,
              "wire_sha256":wire_pin,"original_wire_sha256":OLD,"stage_sha256":args.stage_sha,
              "native_forward_count":reader.calls,"head_reprojection_count":reader.heads,
              "support_widths":widths,"precision":native.REFERENCE_PRECISION,"model_receipt_sha256":native.MODEL_RECEIPT,
              "fidelity":dict(counts),"owner_orientation_opened":False,"hidden_states_serialized":False}
    print(original.publish(native,output,metadata,records),original.RECEIPT_NAME,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for name in ("blind","model-root","native-helper","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--shift",required=True,type=int,choices=range(4))
    parser.add_argument("--shard",required=True,type=int,choices=range(3))
    parser.add_argument("--stage-sha",required=True)
    try:
        run(parser.parse_args())
    except (OSError,RuntimeError,ValueError,TypeError,KeyError,IndexError) as error:
        raise SystemExit(f"Blinded native row crossover stopped ({type(error).__name__}).") from None
