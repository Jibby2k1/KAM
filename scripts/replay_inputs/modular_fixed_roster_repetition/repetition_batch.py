"""Execute exactly the frozen 12 fits with a two-process CPU cap."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from subprocess import run
import sys


def once(repo, work, index):
    with (work / f'fit-log-{index:02d}.txt').open('x', encoding='utf-8') as log:
        run([sys.executable, '-B', str(Path(__file__).with_name('repetition_fit.py')), '--repo', str(repo),
             '--work', str(work), 'fit', '--index', str(index)], stdout=log, stderr=log, check=True)
    print(f'Frozen fit {index + 1}/12 complete.', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--work', required=True, type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(once, args.repo, args.work, index) for index in range(12)]
        for job in futures:
            job.result()
