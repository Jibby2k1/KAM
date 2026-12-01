"""Recompile the standalone Lean proof and verify every public theorem's axioms."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'BalancedBindingInitialization.lean'
MATHLIB_COMMIT = '37df177aaa770670452312393d4e84aaad56e7b6'
NAMESPACE = 'KAM.BalancedBindingInitialization'
EXPECTED = (
    'stationary_of_zero_parity_first_variation',
    'score_first_variation_at_zero_inward',
    'quartet_stationary_at_zero_inward',
    'silu_logistic_stationary_at_zero_inward',
    'silu_target_signal_stationary_at_zero_inward',
    'fixed_weighted_group_average_stationary',
)
STANDARD_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}


def output(command, cwd=None):
    return subprocess.check_output(command, cwd=cwd, text=True, stderr=subprocess.STDOUT)


def check(mathlib, lake, destination):
    current = output(['git','-C',str(mathlib),'rev-parse','HEAD']).strip()
    assert current == MATHLIB_COMMIT
    version = output([str(lake),'env','lean','--version'],mathlib).strip()
    assert 'Lean (version 4.23.0,' in version and '50aaf682e9b74ab92880292a25c68baa1cc81c87' in version
    data = SOURCE.read_bytes()
    source = data.decode('utf-8')
    assert tuple(re.findall(r'^theorem (\w+)',source,re.MULTILINE)) == EXPECTED
    assert not re.search(r'\bsorry\b|^axiom\b|^unsafe\b',source,re.MULTILINE)
    commands = '\n'.join(f'#print axioms {NAMESPACE}.{name}' for name in EXPECTED)
    with TemporaryDirectory(prefix='kam-balanced-binding-lean-') as directory:
        path = Path(directory)/SOURCE.name
        path.write_text(source+'\n'+commands+'\n',encoding='utf-8')
        receipt = output([str(lake),'env','lean','-DwarningAsError=true',str(path)],mathlib)
    assert 'sorryAx' not in receipt
    assert 'warning:' not in receipt and 'error:' not in receipt
    seen = re.findall(r"^'([^']+)' depends on axioms:\s*\[([^\]]*)\]",receipt,re.MULTILINE)
    assert [name for name,_ in seen] == [f'{NAMESPACE}.{name}' for name in EXPECTED]
    normalized = []
    for name, axioms in seen:
        items = {part.strip() for part in axioms.split(',') if part.strip()}
        assert items <= STANDARD_AXIOMS
        normalized.append(f"'{name}' depends on axioms: [{', '.join(sorted(items))}]")
    lines = [version, f'Mathlib commit {current}', 'Compiler -DwarningAsError=true',
             f'{SOURCE.name} {sha256(data).hexdigest()}', *normalized,
             f'Verified {len(seen)} theorem declarations.']
    with destination.open('x',encoding='utf-8') as file:
        file.write('\n'.join(lines)+'\n')
    print(f'Compiled with warnings as errors and verified {len(seen)} public theorems.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mathlib',type=Path,required=True)
    parser.add_argument('--lake',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    check(args.mathlib.resolve(),args.lake.resolve(),args.out)
