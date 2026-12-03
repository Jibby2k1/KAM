#!/usr/bin/env python3
"""Generated commissioning replay, exact coordinate controls, and custody stops."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import census_e676 as e


def question(label, text, rc, value):
    return {'uid': label, 'question': text, 'answer_from': 'table', 'answer_type': 'span',
            'req_comparison': False, 'scale': '', 'derivation': '', 'rel_paragraphs': [],
            'mapping': {'table': [list(rc)]}, 'answer': [value]}


def sample(index):
    table = [['', 'Balance', 'Net'], ['North', str(20*index + 1), str(20*index + 2)],
             ['South', str(20*index + 3), str(20*index + 4)]]
    return {'table': {'uid': f'invented-table-{index}', 'table': table},
            'paragraphs': [{'uid': f'invented-para-{index}', 'text': f'Generated context {index}.'}],
            'questions': [question(f'Q{index}a', f'North Balance of unit {1000+index}?', (1, 1), table[1][1]),
                          question(f'Q{index}b', f'South Net of unit {1000+index}?', (2, 2), table[2][2])]}


def geometry_fixture():
    doc = sample(5)
    table, notes = doc['table']['table'], doc['questions']
    counts = e.diagnose_table(table, notes)
    assert counts['both_axis_endpoints'] == 2 and counts['strong_diagonal_pairs'] == 1
    assert counts['both_header_literals_in_question'] == 2
    wrong = deepcopy(notes)
    wrong[0]['mapping'] = {'table': [[0, 1]]}
    assert e.diagnose_table(table, wrong)['coordinate_or_literal_stop'] == 1
    wrong[0]['mapping'] = {'table': [[1, True]]}
    assert e.diagnose_table(table, wrong)['no_unambiguous_authored_cell'] == 1
    wrong[0]['mapping'] = {'table': [[1, 1], [1, 2]]}
    assert e.diagnose_table(table, wrong)['no_unambiguous_authored_cell'] == 1
    wrong[0]['mapping'] = {'table': [[1, 1]], 'paragraph': {'1': [[0, 1]]}}
    assert e.diagnose_table(table, wrong)['no_unambiguous_authored_cell'] == 1
    wrong[0]['mapping'] = {'table': [[1, 1]]}
    wrong[0]['answer'] = ['not the exact cell']
    assert e.diagnose_table(table, wrong)['coordinate_or_literal_stop'] == 1
    wrong[0]['answer'] = notes[0]['answer']
    wrong[0]['req_comparison'] = True
    assert e.diagnose_table(table, wrong)['extra_reasoning_or_evidence'] == 1
    wrong[0]['req_comparison'] = False
    wrong[0]['question'] += ' The answer might be 101.'
    assert e.diagnose_table(table, wrong)['duplicate_blank_or_echo_target'] == 1
    duplicate = deepcopy(table)
    duplicate[2][1] = duplicate[1][1]
    assert e.diagnose_table(duplicate, notes)['duplicate_blank_or_echo_target'] == 1
    assert e.diagnose_table([*table[:2], table[2][:-1]], notes)['unsupported_bank_shape'] == 1
    assert all(e.numeric(x) for x in ('$1,200', '($33.5)', '−4.05', '43%'))
    assert not any(e.numeric(x) for x in ('January', '-+4', '((3))'))


def managed_tree(lock, dev_bytes):
    dev_sha = e.git_blob(dev_bytes)
    reader_sha = e.git_blob(b'invented publisher reader')
    dbody = b'100644 sample.dev.json\0' + bytes.fromhex(dev_sha)
    directory_sha = hashlib.sha1(f'tree {len(dbody)}\0'.encode() + dbody).hexdigest()
    rbody = b'40000 original\0' + bytes.fromhex(directory_sha) + b'100644 reader.py\0' + bytes.fromhex(reader_sha)
    root_sha = hashlib.sha1(f'tree {len(rbody)}\0'.encode() + rbody).hexdigest()
    tree = {'truncated': False, 'sha': root_sha, 'tree': [
        {'type':'tree','path':'original','mode':'040000','sha':directory_sha},
        {'type':'blob','path':'original/sample.dev.json','mode':'100644','sha':dev_sha,'size':len(dev_bytes)},
        {'type':'blob','path':'reader.py','mode':'100644','sha':reader_sha,'size':len(b'invented publisher reader')}]}
    tree_bytes = e.canonical(tree)
    return ({**lock,'root_git_tree_sha1':root_sha,'git_tree_listing_sha256':e.digest(tree_bytes),
             'git_tree_listing_bytes':len(tree_bytes),
             'development_object':{'path':'original/sample.dev.json','git_blob_sha1':dev_sha,'bytes':len(dev_bytes)},
             'reader_object':{'path':'reader.py','git_blob_sha1':reader_sha,'bytes':len(b'invented publisher reader')}}, tree_bytes)


def cli_fixture(folder, data, expected):
    initial = e.source_lock()
    dev_bytes = e.canonical(data)
    lock, listing = managed_tree({**initial, 'author_contexts':len(data), 'author_questions':sum(len(x['questions']) for x in data)}, dev_bytes)
    raw_lock = e.canonical(lock)
    stage = folder / 'fixture-stage'
    stage.mkdir()
    (stage/'SOURCE_LOCK_E676.json').write_bytes(raw_lock)
    (stage/'TATQA_GIT_TREE.metadata.json').write_bytes(listing)
    (stage/'PROSPECTIVE_E676.md').write_bytes((e.HERE/'PROSPECTIVE_E676.md').read_bytes())
    (stage/'census_e676.py').write_text((e.HERE/'census_e676.py').read_text().replace(e.LOCK_SHA256,e.digest(raw_lock)))
    manifest = ''.join(f'{e.digest(x.read_bytes())}  {x.name}\n' for x in sorted(stage.iterdir())).encode()
    (stage/'E676_STAGE.sha256').write_bytes(manifest)
    dev = folder/'dev.private.json'
    dev.write_bytes(dev_bytes)
    dev.chmod(0o600)
    output = folder/'result.safe.json'

    def run(pin):
        return subprocess.run([sys.executable,'-B', str(stage/'census_e676.py'), '--stage-sha256',e.digest(manifest),
                               '--development',str(dev),'--development-sha256',pin,'--output',str(output)],
                              cwd=stage,capture_output=True,check=False)

    assert run('0'*64).stderr == b'e676-exact-author-development-object\n' and not output.exists()
    bad = dev_bytes.rstrip()+b' '
    assert len(bad) == len(dev_bytes)
    dev.write_bytes(bad)
    assert run(e.digest(bad)).stderr == b'e676-exact-author-development-object\n' and not output.exists()
    dev.write_bytes(dev_bytes)
    result = run(e.digest(dev_bytes))
    assert result.returncode == 0 and result.stdout == b'', result.stderr
    card = e.exact_json(output.read_bytes())
    assert card['passed'] and card['strong_diagonal_observable_components'] == expected and output.stat().st_mode & 0o777 == 0o600
    assert run(e.digest(dev_bytes)).stderr == b'e676-output-path\n'


if __name__ == '__main__':
    geometry_fixture()
    docs = [sample(i) for i in range(1,27)]
    docs[0]['paragraphs'][0]['text'] = docs[1]['paragraphs'][0]['text']
    docs[-1]['table']['table'][2].pop()
    lock = {**e.source_lock(),'author_contexts':len(docs),'author_questions':52}
    summary = e.census(docs,lock)
    assert summary['passed'] and summary['strong_diagonal_observable_components'] == 24
    assert (summary['observable_components'], summary['largest_component_contexts']) == (25,2)
    assert not e.census(docs, {**lock,'floor_both_axis_components':25})['passed']
    with TemporaryDirectory() as scratch:
        cli_fixture(Path(scratch), docs, 24)
    print(json.dumps({'generated_only':True,'exact_source_tree_and_owner_cli_passed':True,
                      'generated_observable_components':25,'generated_both_axis_components':24,
                      'generated_strong_components':24,'generated_ragged_attrition':1},sort_keys=True))
