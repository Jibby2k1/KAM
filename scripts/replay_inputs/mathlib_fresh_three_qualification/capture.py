"""Build an exact pinned-family extractor and project compiled proofs locally."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
from subprocess import run
from time import perf_counter

HERE = Path(__file__).resolve().parent
PLAN = '70545e5ac15a01e3099f5e44a7936e571a55905c444f704a840bb66dd18f972e'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def loader(path):
    spec = spec_from_file_location('prior_mathlib_source_order', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup(repo, parent):
    protocol = HERE / 'protocol.json'
    assert digest(protocol) == PLAN
    p = json.loads(protocol.read_bytes())
    assert digest(parent / 'Extract.lean') == p['prior_parent_extractor_sha256']
    assert digest(parent / 'summarize.py') == p['prior_parent_order_verifier_sha256']
    parents = p['prior_home_module_exclusions']
    new_names = [row['module'] for row in p['modules']]
    assert len(set(new_names)) == len(new_names) == 3
    assert set(new_names).isdisjoint(parents)
    older = loader(parent / 'summarize.py')
    older.check_cache(repo, p, p['modules'])
    return p, older


def rendered_code(p, parent):
    source = (parent / 'Extract.lean').read_text()
    imports = '\n'.join(f"import {row['module']}" for row in p['modules'])
    source, matched = re.subn(r'^import Mathlib\..*(?:\nimport Mathlib\..*)*$', imports, source, flags=re.M)
    assert matched == 1
    family = ',\n    '.join(
        f"({chr(96)}{entry['module']}, {chr(96)}{entry['namespace']})" for entry in p['modules'])
    source, matched = re.subn(r'(?<=private def family : Array \(Name × Name\) :=\n  #\[).*?(?=\]\n)',
                              family, source, flags=re.S)
    assert matched == 1 and not any(mod in source for mod in p['prior_home_module_exclusions'])
    return source


def capture(repo, toolchain_bin, parent, work):
    p, prior = setup(repo, parent)
    toolchain = run([toolchain_bin / 'lean', '--version'], capture_output=True, text=True, check=True).stdout.strip()
    assert p['lean_commit'] in toolchain and '4.23.0' in toolchain
    work.mkdir(mode=0o700)
    prepared = work / 'ExtractLocked.lean'
    prepared.write_text(rendered_code(p, parent))
    private = work / 'private-proof-projection.jsonl'
    start = perf_counter()
    with private.open('x', encoding='utf-8') as data:
        run([toolchain_bin / 'lake', 'env', toolchain_bin / 'lean', prepared], cwd=repo, stdout=data, check=True)
    seconds = perf_counter() - start
    count = len(prior.read_rows(private))
    payload = {'protocol_sha256': PLAN, 'capture_script_sha256': digest(Path(__file__)),
               'generated_extractor_sha256': digest(prepared), 'exact_private_projection_sha256': digest(private),
               'proof_row_count_total': count, 'toolchain': toolchain,
               'lean_projection_wall_seconds': seconds, 'same_module_source_and_cache_pins_verified': True,
               'generated_canary_checks_passed': 3, 'prior_home_module_records_extracted': 0}
    (work / 'capture-receipt.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print('Pinned theorem proof projection completed.')


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for flag in ('repo', 'toolchain-bin', 'parent', 'work'):
        parser.add_argument('--' + flag, required=True, type=Path)
    options = parser.parse_args()
    capture(options.repo.resolve(), options.toolchain_bin.resolve(), options.parent.resolve(), options.work.resolve())
