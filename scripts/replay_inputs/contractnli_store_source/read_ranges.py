"""Reconstruct only the official ContractNLI training member from bounded ranges."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile


def main(footer, train_range, output):
    tail, member = footer.read_bytes(), train_range.read_bytes()
    assert len(tail) == 131_072 and len(member) == 1_667_215
    assert sha256(tail).hexdigest() == '8d3b602659f73c201101886ad5b2b3f74cf20e2ee4a978af34198072116b3a72'
    assert sha256(member).hexdigest() == '9d01ecd05129a48cc3f913ebced8731b4eccc4baa20df8774895e59fa3b047bb'
    with TemporaryFile() as sparse:
        sparse.seek(65_231_841)
        sparse.write(tail)
        sparse.seek(776_011)
        sparse.write(member)
        with ZipFile(sparse) as archive:
            content = archive.read('contract-nli/train.json')
    assert len(content) == 7_608_211
    assert sha256(content).hexdigest() == 'dbceb356cd6203b35b27be94a5fa85e499a81c34c42c89ad53060b39f0257ba5'
    with output.open('xb') as file:
        file.write(content)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('footer', 'train_range', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.footer, args.train_range, args.output)
