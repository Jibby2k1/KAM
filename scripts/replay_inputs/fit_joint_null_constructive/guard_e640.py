"""Run the owner-local proof replay under an independent hard wall limit."""

import os
from pathlib import Path
from subprocess import Popen, TimeoutExpired
import sys


THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def main():
    source = Path(__file__).resolve().with_name('owner_e640.py')
    env = os.environ | dict.fromkeys(THREADS, '2')
    try:
        with Popen([sys.executable, '-B', str(source), *sys.argv[1:]], env=env) as child:
            try:
                return child.wait(timeout=900)
            except TimeoutExpired:
                child.kill()
                child.wait()
                raise SystemExit('e640-independent-wall-stop') from None
    except OSError:
        raise SystemExit('e640-independent-owner-launch-stop') from None


if __name__ == '__main__':
    raise SystemExit(main())
