"""Run each frozen p=31 fit once with two local jobs at a time."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def fit(index):
    log=HERE/'fit-progress'/f'{index:02d}.log'
    with log.open('x',encoding='utf-8') as file:
        subprocess.run([sys.executable,'-B',str(HERE/'coverage_fit.py'),'fit','--index',str(index)],
            cwd=HERE,stdout=file,stderr=subprocess.STDOUT,check=True)
    print(f'Frozen fit {index+1}/12 completed.',flush=True)


if __name__=='__main__':
    os.umask(0o077)
    (HERE/'fit-progress').mkdir()
    with ThreadPoolExecutor(max_workers=2) as runner:
        list(runner.map(fit,range(12)))
