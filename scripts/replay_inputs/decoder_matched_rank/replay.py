"""Repeat the exact E173 two-stage CPU computation with authorized pinned inputs."""
from argparse import ArgumentParser
from hashlib import sha256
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


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def comparable(result):
    omit = {'elapsed_dev_plus_held_seconds', 'elapsed_seconds', 'profile_fixture_seconds', 'projected_held_seconds',
            'original_private_development_sha256', 'development_qualification_sha256',
            'development_episode_commitments_private', 'development_episodes'}
    return {key: value for key, value in result.items() if key not in omit}


def phase(args):
    sys.path[0:0] = [str(args.checkout), str(args.checkout / 'scripts'), str(args.e163_root), str(args.work)]
    import kam_mixed_capability_acquisition as architecture
    if Path(architecture.__file__).resolve() != args.checkout / 'scripts' / 'kam_mixed_capability_acquisition.py':
        raise ValueError('pinned model source resolved outside provided checkout')
    import experiment
    import run as prior
    import torch

    experiment.ROOT = prior.ROOT = args.e163_root
    experiment.REPO = prior.REPO = args.checkout
    experiment.MODELS = prior.MODELS = args.checkpoint_root
    prior.DECODER_SOURCE_MANIFEST = args.checkpoint_root / 'manifest.json'
    import run_e173 as frozen

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (frozen.develop if args.stage == 'dev' else frozen.held)()


def replay(args):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
    previous = {'decoder_prequential_e163': args.e163_root, 'decoder_coordinate_e166': args.e166_root,
                'decoder_whitening_e169': args.e169_root}
    options = ('e163_root', 'e166_root', 'e169_root', 'checkout', 'checkpoint_root')
    with TemporaryDirectory(prefix='e173-replay-') as folder:
        root = Path(folder)
        work = root / 'decoder_matched_rank_e173'
        receipts = work / 'receipts'
        receipts.mkdir(parents=True, mode=0o700)
        for name, path in previous.items():
            (root / name).symlink_to(path, target_is_directory=True)
        for name in ('PROTOCOL.md', 'design.json', 'run_e173.py'):
            copy2(PACKAGE / name, work / name)
        copy2(PACKAGE / 'receipts' / 'design-lock.json', receipts)
        argv = [sys.executable, '-B', str(Path(__file__).resolve()), '--work', str(work)]
        for name in options:
            argv.extend(('--' + name.replace('_', '-'), str(getattr(args, name))))
        subprocess.run([*argv, '--stage', 'dev'], check=True, timeout=120, env=env, capture_output=True)
        dev_path = receipts / 'development-qualification.json'
        development = load(dev_path)
        dev_reference = load(PACKAGE / 'receipts' / 'development-summary.json')
        if (comparable(development) != comparable(dev_reference)
                or len(development['development_episode_commitments_private']) != dev_reference['development_episodes']):
            raise ValueError('regenerated development or projection differs')
        subprocess.run([*argv, '--stage', 'held'], check=True, timeout=120 - development['elapsed_seconds'], env=env, capture_output=True)
        held = load(receipts / 'held-outcome.json')
        if (comparable(held) != comparable(load(PACKAGE / 'receipts' / 'held-outcome.json'))
                or held['development_qualification_sha256'] != digest(dev_path)):
            raise ValueError('regenerated held results or custody differ')
    print('E173 offline CPU replay reproduced development, projection hashes, held-set hash, and held results.')


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ('e163-root', 'e166-root', 'e169-root', 'checkout', 'checkpoint-root'):
        parser.add_argument('--' + flag, type=lambda path: Path(path).resolve(strict=True), required=True)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--stage', choices=('dev', 'held'))
    args = parser.parse_args()
    if args.stage:
        phase(args)
    else:
        try:
            replay(args)
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            raise SystemExit(f'E173 replay failed with {type(err).__name__}.') from None


if __name__ == '__main__':
    main()
