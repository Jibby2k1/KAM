"""Replay the exact E175 stop against the authorized private source capture."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def replay(archive_root):
    planned = load(PACKAGE / 'receipts' / 'pre-native-lock.json')['source_sha256']
    capture = load(PACKAGE / 'receipts' / 'native-capture.json')['objects']
    metadata = {name: digest for name, digest in planned.items() if name.startswith('publisher-metadata')}
    native = {obj['path']: obj['sha256'] for obj in capture}
    with TemporaryDirectory(prefix='e175-offline-') as folder:
        work = Path(folder)
        receipts = work / 'receipts'
        receipts.mkdir(mode=0o700)
        for name, expected in {**metadata, **native}.items():
            source = archive_root / name
            if sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError('recorded publisher source hash differs')
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
        for item in PACKAGE.iterdir():
            if item.is_file():
                copy2(item, work / item.name)
        for item in (PACKAGE / 'receipts').iterdir():
            if item.name != 'source-qualification.json':
                copy2(item, receipts / item.name)
        subprocess.run([sys.executable, '-B', str(work / 'qualify_v2.py')], cwd=work, check=True,
                       timeout=120, capture_output=True)
        expected = PACKAGE / 'receipts' / 'source-qualification.json'
        if (receipts / expected.name).read_bytes() != expected.read_bytes():
            raise ValueError('reproduced source aggregate differs')
        if (work / 'native-private' / 'qualified-rosters.json').exists():
            raise ValueError('source gate unexpectedly opened a roster')
    print('E175 exact offline replay reproduced the source-capacity stop.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    args = parser.parse_args()
    try:
        replay(args.archive_root.resolve(strict=True))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'E175 offline replay failed with {type(exc).__name__}.') from None


if __name__ == '__main__':
    main()
