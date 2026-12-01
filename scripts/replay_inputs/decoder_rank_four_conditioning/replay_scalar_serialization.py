"""Write NumPy scalar receipt fields as ordinary JSON scalars for the locked E181 runner."""
from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import torch

import run_e181 as frozen


def scalar_json(item):
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(f'Unexpected receipt field {type(item).__name__}')


def receipt(name, record):
    path = frozen.RECEIPTS / name
    blob = (json.dumps(record, sort_keys=True, indent=2, default=scalar_json) + '\n').encode()
    with path.open('xb') as handle:
        handle.write(blob)
    return sha256(blob).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev','held'))
    args = parser.parse_args()
    lock = frozen.load(frozen.RECEIPTS / 'serialization-recovery-lock.json')
    for name, expected in lock['source_sha256'].items():
        if frozen.digest(frozen.ROOT / name) != expected:
            raise ValueError('E181 serialization repair custody differs')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    frozen.receipt = receipt
    (frozen.develop if args.stage == 'dev' else frozen.held)()


if __name__ == '__main__':
    main()
