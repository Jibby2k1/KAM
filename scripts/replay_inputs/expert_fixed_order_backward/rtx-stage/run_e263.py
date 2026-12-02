"""Run the exact E258 experiment with only its device admission changed."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

import readiness_e258


STUDY = 'kam-e263-k1-expert-fixed-order-backward-rtx-v1'
EXPECTED_GPU = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
E258_SHA = 'bb301e0c4323d7f844dd3b57b1e7e1721568ecb7218c434dba53b26fc505430f'


def scope_for_rtx(original):
    if original['gpu'] != 'NVIDIA L4' or original['study'] != 'kam-e258-k1-expert-fixed-order-backward-v1':
        raise ValueError('wrong original E258 study and runtime')
    return {**original, 'gpu': EXPECTED_GPU, 'study': STUDY}


def run(args):
    raw = args.e258_aggregate.read_bytes()
    if sha256(raw).hexdigest() != E258_SHA:
        raise ValueError('original E258 aggregate changed')
    prior = json.loads(raw)
    if not (prior['exact_gates_passed'] and prior['all_registered_wall_speed_gates_passed']
            and prior['isolated_kernel_replacement_observed_all_layouts'] and len(prior['trajectories']) == 8):
        raise ValueError('original L4 qualification missing')
    original = readiness_e258.lock()
    replacement = scope_for_rtx(original)
    if {key for key in original if original[key] != replacement[key]} != {'gpu', 'study'}:
        raise ValueError('RTX replication changed original experimental controls')
    readiness_e258.lock = lambda: replacement
    args.local = False
    readiness_e258.main(args)


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--e258-aggregate', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    opts = parser.parse_args()
    opts.output.mkdir(mode=0o700)
    try:
        run(opts)
    except (ValueError, AssertionError, RuntimeError, OSError, ImportError) as failure:
        readiness_e258.old.prior.write_json(opts.output/'stop.json', {
            'study': STUDY, 'passed': False, 'generated_only': True, 'timing_promoted': False,
            'failure': type(failure).__name__, 'reason': str(failure)[:500],
        })
        raise
