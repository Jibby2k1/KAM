"""Reproduce the committed E169 dev-only stop from authorized local inputs."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def declock(result):
    omitted = {'elapsed_seconds', 'projected_held_seconds', 'dev_episode_ids_private',
               'original_private_qualification_sha256'}
    return {k: v for k, v in result.items() if k not in omitted}


def phase(args):
    sys.path[0:0] = [str(args.checkout), str(args.checkout / 'scripts'), str(args.e163_root), str(args.work)]
    import kam_mixed_capability_acquisition as architecture
    if Path(architecture.__file__).resolve() != args.checkout / 'scripts' / 'kam_mixed_capability_acquisition.py':
        raise ValueError('model source resolved outside the provided checkout')
    import experiment
    import run as prior
    import numpy as np
    import torch

    experiment.ROOT = prior.ROOT = args.e163_root
    experiment.REPO = prior.REPO = args.checkout
    experiment.MODELS = prior.MODELS = args.checkpoint_root
    prior.DECODER_SOURCE_MANIFEST = args.checkpoint_root / 'manifest.json'
    import run_e169 as frozen

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    frozen.develop()
    result = load(args.work / 'receipts' / 'qualification.json')
    expected = load(PACKAGE / 'receipts' / 'qualification-summary.json')
    if declock(result) != declock(expected):
        raise ValueError('frozen dev qualification differs')
    svd = load(PACKAGE / 'receipts' / 'independent-rank-readback.json')
    panel = experiment.episode(frozen.PLAN['dev'])
    for seed, (branches, _) in frozen.encode_models(panel).items():
        for branch in frozen.BRANCHES:
            rows = branches[branch].reshape(-1, 32).astype(np.float64)
            spectrum = np.linalg.svd(rows, compute_uv=False) ** 2 / len(rows)
            rank = np.count_nonzero(spectrum > spectrum[0] * frozen.PLAN['eigenvalue_relative_cutoff'])
            floor = frozen.PLAN['ridge_trace_fraction'] * spectrum.sum() / len(spectrum)
            count = np.count_nonzero(spectrum <= floor)
            reference = svd['readback'][seed][branch]
            eig = expected['development_qualifications'][seed]['branches'][branch]['raw_second_moment_eigenvalues']
            delta = np.max(np.abs(spectrum[::-1] - eig)) / spectrum[0]
            if (rank, count) != (reference['raw_rank'], reference['eigenvalues_at_or_below_ridge_mass']) or delta > 1e-12:
                raise ValueError('independent dev-only SVD readback differs')
    for name in ('held.json', 'private_maps.json'):
        if (args.work / 'receipts' / name).exists():
            raise ValueError('unexpected held or durable map receipt')


def replay(args):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
    with TemporaryDirectory(prefix='e169-dev-replay-') as temp:
        root = Path(temp)
        work = root / 'decoder_whitening_e169'
        receipts = work / 'receipts'
        receipts.mkdir(parents=True, mode=0o700)
        for name, path in (('decoder_prequential_e163', args.e163_root),
                           ('decoder_coordinate_e166', args.e166_root)):
            (root / name).symlink_to(path, target_is_directory=True)
        for name in ('PROTOCOL.md', 'design.json', 'run_e169.py'):
            copy2(PACKAGE / name, work / name)
        copy2(PACKAGE / 'receipts' / 'design-lock.json', receipts)
        argv = [sys.executable, '-B', str(Path(__file__).resolve()), '--work', str(work),
                '--e163-root', str(args.e163_root), '--e166-root', str(args.e166_root),
                '--checkout', str(args.checkout), '--checkpoint-root', str(args.checkpoint_root)]
        subprocess.run(argv, check=True, timeout=120, env=env, capture_output=True)
    print('E169 offline CPU replay reproduced the dev stop and the six independent SVD counts.')


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('e163-root', 'e166-root', 'checkout', 'checkpoint-root'):
        parser.add_argument('--' + flag, type=lambda p: Path(p).resolve(strict=True), required=True)
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    if args.work:
        phase(args)
    else:
        try:
            replay(args)
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            raise SystemExit(f'E169 replay failed with {type(err).__name__}.') from None


if __name__ == '__main__':
    main()
