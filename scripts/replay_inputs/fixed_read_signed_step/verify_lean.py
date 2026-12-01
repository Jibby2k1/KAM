"""Verify the oscillating fixed-read certificate and its scoped axiom audit."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import re
from shutil import copyfile
from subprocess import check_output
from tempfile import TemporaryDirectory

THEOREMS = ('nonpositive_powers_in_first_step_envelope', 'line_coefficient_first',
            'signed_line_coefficient_envelope', 'oscillating_affine_gap_positive_all_steps',
            'oscillating_fixed_path_separation_iff', 'signed_routed_path_certified_from_first_step')
AXIOMS = ('propext', 'Classical.choice', 'Quot.sound')
LEAN = ('4.23.0', '50aaf682e9b74ab92880292a25c68baa1cc81c87')
MATHLIB = '37df177aaa770670452312393d4e84aaad56e7b6'
SOURCE_FILES = {'FixedReadLeastSquares.lean': '30f551f8a171811674d0848419b1c913c9d460bbf5f0f641103b2ce502692fc8',
                'FixedReadSignedStep.lean': '8eac8306ad2fc540d2d2ebb5b82affbcb098a7f48455ad034d2e9b4166c7296a'}


def canonical(audit_text):
    pattern = r"'KAM\.FixedReadSignedStep\.([^']+)' depends on axioms: \[([^]]*)\]"
    rows = tuple((name, tuple(axiom.strip() for axiom in block.split(',')))
                 for name, block in re.findall(pattern, audit_text))
    assert rows == tuple((name, AXIOMS) for name in THEOREMS)
    return rows


def verify(root, mathlib, lake, lean):
    source = {name: root / name for name in SOURCE_FILES}
    source['FixedReadLeastSquares.lean'] = root.parent / 'fixed_read_least_squares/FixedReadLeastSquares.lean'
    for title, path in source.items():
        assert sha256(path.read_bytes()).hexdigest() == SOURCE_FILES[title]
    audit = root / 'lean-audit.txt'
    expected = [f'Lean {LEAN[0]} {LEAN[1]}', f'Mathlib {MATHLIB}',
                *(f'{name} {hashed}' for name, hashed in SOURCE_FILES.items()),
                *(f'{name}: {", ".join(AXIOMS)}' for name in THEOREMS)]
    assert audit.read_text().splitlines() == expected
    if mathlib is None:
        print('Verified both pinned source fingerprints and six archived standard-axiom reports.')
        return
    assert all((lake, lean))
    assert all(part in check_output([lean, '--version'], text=True) for part in LEAN)
    assert check_output(['git', '-C', mathlib, 'rev-parse', 'HEAD'], text=True).strip() == MATHLIB
    build_env = dict(os.environ, PATH=f'{Path(lean).resolve().parent}{os.pathsep}{os.environ["PATH"]}')
    lean_path = check_output([lake, 'env', 'printenv', 'LEAN_PATH'], text=True, cwd=mathlib, env=build_env).strip()
    with TemporaryDirectory() as work:
        build_env['LEAN_PATH'] = f'{work}{os.pathsep}{lean_path}'
        for name, file in source.items():
            copyfile(file, Path(work) / name)
            actual = check_output([lean, '-DwarningAsError=true', '-o', name.replace('.lean', '.olean'), name],
                                  text=True, cwd=work, env=build_env)
            assert actual.strip() == ''
        wrapper = Path(work) / 'CheckAxioms.lean'
        wrapper.write_text('import FixedReadSignedStep\n'
                           + '\n'.join(f'#print axioms KAM.FixedReadSignedStep.{name}' for name in THEOREMS)
                           + '\n')
        canonical(check_output([lean, '-DwarningAsError=true', wrapper.name], text=True, cwd=work, env=build_env))
    print('Recompiled the pinned dependency and all six theorems with warnings as errors.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mathlib', type=Path)
    parser.add_argument('--lake', type=Path)
    parser.add_argument('--lean', type=Path)
    args = parser.parse_args()
    verify(Path(__file__).resolve().parent, args.mathlib, args.lake, args.lean)
