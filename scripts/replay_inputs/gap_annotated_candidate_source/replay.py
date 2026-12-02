"""Verify exact authorized E188 captures and reproduce the aggregate offline."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent


def replay(archive, reservations):
    with TemporaryDirectory(prefix='e188-replay-') as directory:
        parent = Path(directory)
        study = parent / 'context_ambiguity_source_e188'
        receipts = study / 'receipts'
        receipts.mkdir(parents=True, mode=0o700)
        for name in ('author-source-private', 'publisher-meta-private'):
            (study / name).symlink_to((archive / name).resolve(strict=True), target_is_directory=True)
        for name in ('vitaminc_canonical_capacity_v3', 'tabfact_small_source'):
            (parent / name).symlink_to((reservations / name).resolve(strict=True), target_is_directory=True)
        for name in ('GAP_PROTOCOL.md', 'SOURCE_METADATA.md', 'metadata-scope-freeze.json',
                     'gap-design.json', 'acquire_gap.py', 'qualify_gap.py', 'verify_gap.py'):
            copy2(PACKAGE / name, study / name)
        for name in ('pre-source-lock.json', 'native-capture.json'):
            copy2(PACKAGE / 'receipts' / name, receipts / name)

        def generated(name):
            subprocess.run([sys.executable, '-B', name], cwd=study, capture_output=True,
                           check=True, timeout=90, umask=0o077)

        generated('qualify_gap.py')
        generated('verify_gap.py')
        for name in ('source-qualification.json', 'independent-source-readback.json'):
            if (receipts / name).read_bytes() != (PACKAGE / 'receipts' / name).read_bytes():
                raise ValueError('reproduced aggregate commitments differ')
    print('E188 offline replay reproduced the two aggregate receipts and verified 480 private source joins.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--reservation-root', type=Path, required=True)
    args = parser.parse_args()
    try:
        replay(args.archive_root.resolve(strict=True), args.reservation_root.resolve(strict=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f'E188 offline replay failed with {type(error).__name__}.') from None


if __name__ == '__main__':
    main()
