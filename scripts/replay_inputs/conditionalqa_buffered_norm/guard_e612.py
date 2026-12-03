"""Run the E612 owner-local command with a portable hard wall timeout."""

import os
from pathlib import Path
from subprocess import Popen, TimeoutExpired
import sys


WALL = 900
THREAD_VARS = ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
               "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")


def run_guarded(command, seconds, env):
    with Popen(command,env=env) as child:
        try:
            return child.wait(timeout=seconds)
        except TimeoutExpired:
            child.kill()
            child.wait()
            raise


def main():
    owner = Path(__file__).resolve().with_name("owner_e612.py")
    env = {**os.environ,**dict.fromkeys(THREAD_VARS,"2")}
    return run_guarded([sys.executable,"-B",str(owner),*sys.argv[1:]],WALL,env)


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except TimeoutExpired:
        raise SystemExit("e612-external-wall-stop") from None
    except OSError:
        raise SystemExit("e612-external-launch-stop") from None
