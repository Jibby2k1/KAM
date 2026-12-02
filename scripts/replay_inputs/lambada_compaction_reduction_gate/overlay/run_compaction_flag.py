"""E202 generated end-to-end compaction fidelity and conditional timing."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, require, write
from compact import RESTRICTED
from compaction_flag import decisions, measure_case, run_case
from diagnose import APPLICATION_LIMIT, ASSIGNMENTS, DEVICE_LIMIT
from legacy_runner import clear, peaks, runtime
from probe import full_fixture_rows
from reduction import flag_get
from run_compaction import loaders
from run_projection import SEEDS
from runner import setup_inputs

STUDY = 'kam-e202-generated-reader-bf16-compaction-flag-v1'
E198_PIN = 'ddad6752116220aa2d99479a01d0d2e8cb1a3d108c302fee268d1c25b828f1a1'


def main(args):
    import torch

    start = monotonic()
    cfg = plan()
    _, base, pins = setup_inputs(cfg)
    previous = checked(HERE/'e198-historical-generated-summary.json', E198_PIN)
    require(previous['logical_cases']==27 and previous['registered_decisions']['e192_true_baseline_reproduced']
            and not previous['registered_decisions']['primary_k_width_bit_parity_restored']
            and digest(HERE/'PROTOCOL_E202.md')==args.protocol and
            checked(HERE/'compaction-flag-cpu-fixture.json',args.fixture)['passed'] and
            tuple(map(tuple,cfg['checkpoints'][:3]))==ASSIGNMENTS, 'E202 antecedent source or fixture changed')
    gpu_runtime = runtime(torch,args.model_root,cfg,base)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    begin_flag = flag_get(torch)
    require(begin_flag is True and torch.get_float32_matmul_precision()=='highest' and not torch.backends.cuda.matmul.allow_tf32,
            'unexpected default flag or inherited FP32 settings')
    args.work.mkdir(mode=0o700)

    def guard():
        require(monotonic()-start<APPLICATION_LIMIT,'E202 application ceiling reached before valid terminal')
        require(max(peaks(torch).values())<=DEVICE_LIMIT,'E202 exceeded GPU allocated/reserved ceiling')

    all_cases = []
    fidelity = {}
    for assignment in ASSIGNMENTS:
        guard()
        torch.cuda.reset_peak_memory_stats()
        model, compact, pad, load = loaders(args,cfg,pins,assignment)
        tag = key(assignment)
        try:
            measurements = {}
            for seed in SEEDS:
                row = {}
                for mode in RESTRICTED:
                    guard()
                    case = run_case(torch,model,compact,full_fixture_rows(seed),mode,pad,'cuda',
                                    renumber_check=(seed==SEEDS[0] and mode=='keep_a'))
                    all_cases.append(case)
                    row[mode] = case
                measurements[str(seed)] = row
            guard()
            fidelity[tag] = write(args.work/f'fidelity-{tag}.json',{'assignment':assignment,'by_seed':measurements,
                                  'load_seconds':load,'device_peak':peaks(torch)},sync=True)
        finally:
            model.stack.close()
            del model,compact
            clear(torch)
    decision = decisions(all_cases)
    gate_pin = write(args.work/'fidelity-gate.json',{'decision':decision,'fidelity_file_hashes':fidelity,
                                                    'completed_cases':len(all_cases)},sync=True)
    timing_hashes = {}
    if decision['timing_admitted']:
        case_order = 0
        for assignment in ASSIGNMENTS:
            guard()
            torch.cuda.reset_peak_memory_stats()
            model, compact, pad, load = loaders(args,cfg,pins,assignment)
            tag = key(assignment)
            try:
                by_seed = {}
                for seed in SEEDS:
                    timed = {}
                    for mode in RESTRICTED:
                        timed[mode] = measure_case(torch,model,compact,full_fixture_rows(seed),mode,pad,case_order,guard)
                        case_order += 1
                    by_seed[str(seed)] = timed
                guard()
                timing_hashes[tag] = write(args.work/f'timing-{tag}.json',{'assignment':assignment,'by_seed':by_seed,
                                           'load_seconds':load,'device_peak':peaks(torch),'fidelity_gate_sha256':gate_pin},sync=True)
            finally:
                model.stack.close()
                del model,compact
                clear(torch)
    guard()
    require(flag_get(torch) is begin_flag,'E202 did not restore initial CUDA flag')
    write(args.work/'terminal.json',{'status': 'generated-complete-timed' if timing_hashes else 'generated-complete-timing-withheld',
          'study':STUDY,'runtime':{**gpu_runtime,'torch_git_version':torch.version.git_version,'cuda_runtime':torch.version.cuda},
          'initial_and_final_allow_bf16_reduced_precision_reduction':begin_flag,'allow_tf32':False,
          'untouched_native_source_opened':False,'native_input_interface':False,'generated_only':True,
          'fidelity_gate_sha256':gate_pin,'timing_file_hashes':timing_hashes,'source_e198_summary_sha256':E198_PIN,
          'protocol_sha256':args.protocol,'cpu_fixture_sha256':args.fixture,'generated_seeds':SEEDS,
          'generated_restricted_views':RESTRICTED,'elapsed_s':monotonic()-start},sync=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('model-root','work'):
        p.add_argument('--'+name,required=True,type=Path)
    for name in ('fixture','protocol'):
        p.add_argument('--'+name,required=True)
    main(p.parse_args())
