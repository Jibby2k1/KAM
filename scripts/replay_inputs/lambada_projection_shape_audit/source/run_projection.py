"""Generated-only E192 isolated projection on three pinned Llama assignments."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, require, write
from compact import RESTRICTED
from diagnose import APPLICATION_LIMIT, ASSIGNMENTS, DEVICE_LIMIT
from legacy_runner import clear, peaks, runtime
from probe import full_fixture_rows
from projection import run_case
from run_compaction import loaders
from runner import setup_inputs


SEEDS=(188123,625907,713411)
STUDY="kam-e192-isolated-key-projection-v1"


def main(args):
    import torch

    started=monotonic()
    cfg=plan()
    _,base,pins=setup_inputs(cfg)
    require(tuple(map(tuple,cfg["checkpoints"][:3]))==ASSIGNMENTS,"Original checkpoint choices changed")
    require(checked(HERE/"projection-cpu-fixture.json",args.fixture)["passed"] and
            digest(HERE/"PROJECTION_PROTOCOL.md")==args.protocol,"E192 generated CPU or source commitment changed")
    args.work.mkdir(mode=0o700)
    env=runtime(torch,args.model_root,cfg,base)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    require(torch.get_float32_matmul_precision()=="highest" and not torch.backends.cuda.matmul.allow_tf32,
            "CUDA TF32 is not disabled for the common FP32 matmul")
    frozen_flags={"fp32_matmul_precision":torch.get_float32_matmul_precision(),
                  "allow_tf32":torch.backends.cuda.matmul.allow_tf32,
                  "stock_allow_bf16_reduced_precision_reduction":torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}

    def guard():
        require(monotonic()-started<APPLICATION_LIMIT,"E192 application wall guard reached")
        require(max(peaks(torch).values())<=DEVICE_LIMIT,"E192 80 GiB device guard reached")

    pins_out={}
    for assignment in ASSIGNMENTS:
        guard()
        torch.cuda.reset_peak_memory_stats()
        masked,compact,pad,load_seconds=loaders(args,cfg,pins,assignment)
        results={}
        for seed in SEEDS:
            rows=full_fixture_rows(seed)
            by_mode={}
            for mode in RESTRICTED:
                guard()
                measured=assignment==ASSIGNMENTS[0] and seed==SEEDS[0]
                by_mode[mode]=run_case(torch,masked,compact,rows,mode,pad,"cuda",seed==SEEDS[0],measured)
            results[str(seed)]=by_mode
        torch.cuda.synchronize()
        guard()
        assignment_key=key(assignment)
        output=args.work/f"isolated-{assignment_key}.json"
        pins_out[assignment_key]=write(output,{"assignment":assignment,"by_generated_seed":results,
                "load_seconds":load_seconds,"device_peak":peaks(torch)},sync=True)
        masked.stack.close()
        del masked,compact
        clear(torch)
    write(args.work/"terminal.json",{"status":"generated-only-complete","study":STUDY,"runtime":env,
          "projection_precision":frozen_flags,"source_seeds":SEEDS,"registered_views":RESTRICTED,
          "native_input_interface":False,"held_wire_opened":False,"artifact_sha256s":pins_out,
          "protocol_sha256":args.protocol,"cpu_fixture_sha256":args.fixture,"elapsed_s":monotonic()-started},sync=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("model-root","work"):
        parser.add_argument("--"+name,required=True,type=Path)
    for name in ("fixture","protocol"):
        parser.add_argument("--"+name,required=True)
    main(parser.parse_args())
