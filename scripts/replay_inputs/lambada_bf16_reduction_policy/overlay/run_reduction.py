"""E198 generated CUDA projection comparisons over three pinned checkpoint assignments."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, require, write
from compact import RESTRICTED
from diagnose import APPLICATION_LIMIT, ASSIGNMENTS, DEVICE_LIMIT
from legacy_runner import clear, peaks, runtime
from probe import full_fixture_rows
from reduction import flag_get, run_case
from run_compaction import loaders
from run_projection import SEEDS
from runner import setup_inputs

STUDY = 'kam-e198-generated-bf16-reduction-flag-v1'
HISTORICAL_PIN = 'e5d2c70fddb862bb9963bdcfb1aedcd6162ec055d2466a5d765ea493a1635d6d'


def main(args):
    import torch

    started = monotonic()
    cfg = plan()
    _, base, pins = setup_inputs(cfg)
    require(tuple(map(tuple, cfg['checkpoints'][:3])) == ASSIGNMENTS, 'generated checkpoint selections changed')
    require(digest(HERE/'PROTOCOL_E198.md') == args.protocol and
            checked(HERE/'reduction-cpu-fixture.json', args.fixture)['passed'] and
            checked(HERE/'e192-historical-generated-summary.json', HISTORICAL_PIN)['logical_cases'] == 27,
            'generated protocol, fixture or historical source pin changed')
    env = runtime(torch, args.model_root, cfg, base)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.get_float32_matmul_precision() == 'highest' and not torch.backends.cuda.matmul.allow_tf32,
            'expected full FP32 comparator with TF32 disabled')
    initial_flag = flag_get(torch)
    props = torch.cuda.get_device_properties(0)
    args.work.mkdir(mode=0o700)

    def guard():
        require(monotonic()-started < APPLICATION_LIMIT, 'E198 application wall limit')
        require(max(peaks(torch).values()) <= DEVICE_LIMIT, 'E198 device memory limit')

    output_hashes = {}
    for assignment in ASSIGNMENTS:
        guard()
        torch.cuda.reset_peak_memory_stats()
        model, compact, pad, load_seconds = loaders(args, cfg, pins, assignment)
        try:
            results = {}
            for seed in SEEDS:
                rows = full_fixture_rows(seed)
                by_view = {}
                for mode in RESTRICTED:
                    guard()
                    measured = assignment == ASSIGNMENTS[0] and seed == SEEDS[0]
                    by_view[mode] = run_case(torch, model, compact, rows, mode, pad, 'cuda', measured)
                results[str(seed)] = by_view
            torch.cuda.synchronize()
            guard()
            tag = key(assignment)
            output_hashes[tag] = write(args.work/f'flag-{tag}.json', {'assignment': assignment,
                'by_seed': results, 'load_seconds': load_seconds, 'device_peak': peaks(torch)}, sync=True)
        finally:
            model.stack.close()
            del model, compact
            clear(torch)
    ending_flag = flag_get(torch)
    require(ending_flag is initial_flag, 'original BF16 flag was not restored for entire pipeline')
    guard()
    write(args.work/'terminal.json', {'status': 'generated-only-complete', 'study': STUDY,
          'runtime': {**env, 'torch_git_version': torch.version.git_version, 'cuda_runtime': torch.version.cuda,
                      'cuda_device_capability': [props.major, props.minor]},
          'backend_precision': {'allow_tf32': False, 'fp32_matmul_precision': 'highest',
                                'initial_allow_bf16_reduced_precision_reduction': initial_flag,
                                'ending_allow_bf16_reduced_precision_reduction': ending_flag},
          'seeds': SEEDS, 'views': RESTRICTED, 'historical_e192_summary_sha256': HISTORICAL_PIN,
          'protocol_sha256': args.protocol, 'cpu_fixture_sha256': args.fixture, 'aggregate_artifact_sha256s': output_hashes,
          'native_wire_opened': False, 'contains_per_coordinate_tensors': False, 'elapsed_s': monotonic()-started}, sync=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--model-root', required=True, type=Path)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--fixture', required=True)
    p.add_argument('--protocol', required=True)
    main(p.parse_args())
