#!/usr/bin/env python3
"""Generated source, exact geometry, archive boundary and custody checks."""

import csv
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings
import zipfile

import census_e672 as e

HERE = Path(__file__).resolve().parent


def csv_bytes(rows, delimiter):
    buf = io.StringIO(newline='')
    csv.writer(buf, delimiter=delimiter, lineterminator='\n').writerows(rows)
    return buf.getvalue().encode()


def cells(bank, observations):
    return [(e.norm(q), '0', "[('%d,%d')]" % (r, c), bank[r + 1][c]) for q, r, c in observations]


def geometry_fixture():
    bank = [['', 'Kategorie Nord', 'Kategorie Süd', 'Spare'],
            ['Stadt Köln', '11', '21', ''], ['Stadt Bonn', '31', '41', '50']]
    notes = cells(bank, [('Stadt Köln und Kategorie Nord?', 0, 1), ('Bonn und Süden?', 1, 2)])
    got = e.count_table(bank, notes)
    assert got['both_axis_endpoints'] == 2 and got['strong_gadget_question_pairs'] == 1
    assert got['both_axis_endpoints_both_headers_literal'] == 1
    assert got['both_axis_endpoints_neither_header_literal'] == 1
    assert e.count_table(bank, notes + notes[:1])['repeated_question_rows'] == 1
    assert e.count_table(bank, notes + [(notes[0][0], '0', '(0,2)', '21')])['inconsistent_question_labels'] == 1
    assert e.count_table(bank, [('target 111', '0', '(0,1)', '11')])['both_axis_endpoints'] == 1
    assert e.count_table(bank, [('target 11', '0', '(0,1)', '11')])['target_identity_or_echo_stop'] == 1
    assert e.count_table(bank, [('wrong answer', '0', '(0,2)', '11')])['literal_answer_mismatch'] == 1
    assert e.count_table(bank, [('wrong index', '0', '(2,1)', '11')])['literal_answer_mismatch'] == 1
    assert e.count_table(bank, [('turn wrong', '1', '(0,1)', '11')])['unreadable_coordinate_or_turn'] == 1
    assert e.count_table(bank, [('set', '0', '[(0,1),(1,2)]', '11')])['unreadable_coordinate_or_turn'] == 1
    assert e.count_table([bank[0], bank[1], bank[2][:-1]], notes)['unsupported_bank_shape_tables'] == 1
    same = [list(r) for r in bank]
    same[2][0] = 'STADT  KÖLN'
    assert e.count_table(same, notes)['ambiguous_axis_headers_tables'] == 1
    same[2][0] = 'Stadt Bonn'
    same[2][3] = '11'
    assert e.count_table(same, notes)['target_identity_or_echo_stop'] == 1
    assert e.csv_rows(csv_bytes([['', 'Semi; kolon', 'Quotes "hörbar"']], ';'), ';')[0][2] == 'Quotes "hörbar"'

    # Enumerate all 256 simple rectangles independently of the implementation's
    # combinations of qualified endpoints. For this 2x2 each lane has one rival.
    # Four distinct numeric entries iff both diagonals become strict gadgets.
    options = ('', '1', '2', '3')
    # Include four-value positive rectangles while preserving varied blank/repeat cases.
    checked = 0
    for values in tuple(itertools.product(options, repeat=4)) + tuple(itertools.permutations('1234')):
        grid = [['', 'Nord', 'Süd'], ['Erste', *values[:2]], ['Zweite', *values[2:]]]
        labels = [(f'generated query {letter}', r, c) for letter, (r, c) in zip('abcd',
                  itertools.product(range(2), range(1, 3)), strict=True)]
        result = e.count_table(grid, cells(grid, labels))
        tied = sum(values.count(value) == 1 and value != '' and values[i ^ 1] != ''
                   and values[i ^ 2] != '' for i, value in enumerate(values))
        strong = 2 if all(values) and len(set(values)) == 4 else 0
        assert (result['both_axis_endpoints'], result['strong_gadget_question_pairs']) == (tied, strong)
        checked += 1
    return checked


def make_archive(root, lock, payloads, *, corrupt=False, duplicate=False):
    root.mkdir()
    archive = root / 'archive.private.zip'
    prefix = 'GermanTQAdataset-' + lock['commit'] + '/'
    government, _ = e.lineage(lock)
    target = e.PREFIX + min(government)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, contents in sorted(payloads.items()):
            if corrupt and name == target:
                contents = b'X' + contents[1:]
            z.writestr(prefix + name, contents)
        if duplicate:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                z.writestr(prefix + target, payloads[target])
    archive.chmod(0o600)
    return archive


def integration(root):
    lock = {
        'commit': 'f' * 40, 'government_tables': 59, 'government_family_count': 59, 'bank_tables': 1,
        'archive_member_cap': 512, 'archive_max_bytes': 3 * 2**20, 'uncompressed_max_bytes': 3 * 2**20,
        'upstream_bank_report_component_ceiling': 3,
    }
    annotation = [e.BASE_HEADER]
    payloads = {'LICENSE': b'generated fixture', 'dataset/tables/mock-bank.csv': b'\xff do not read',
                'dataset/training_sustainability.csv': b'\xff do not read',
                'dataset/test_data.csv': b'\xff do not read'}
    for i in range(1, 60):
        tag = f'{90000 + i:05d}'
        name = f'{tag}-0001.csv'
        bank = [['Stadt', 'Energie', 'Wasser'],
                ['Nord', f'{16*i+1}', f'{16*i+2}'], ['Süd', f'{16*i+3}', f'{16*i+4}']]
        payloads[e.PREFIX + name] = csv_bytes(bank, ';')
        annotation += [[tag, '0', '0', f'Energie im Norden für Fall {tag}?', name, "[('0,1')]", bank[1][1]],
                       [tag, '1', '0', f'Wasser im Süden für Fall {tag}?', name, "[('1,2')]", bank[2][2]]]
    annotation.append(['bank', 'arbitrary', 'later', 'ignore', 'mock-bank.csv', 'not a coordinate', 'ignore'])
    payloads['dataset/training.csv'] = csv_bytes(annotation, ',')
    lock['objects'] = {name: {'bytes': len(blob), 'git_blob_sha1': e.blob_sha(blob)}
                       for name, blob in payloads.items()}
    stage = root / 'fixture-stage'
    stage.mkdir()
    protocol = b'local synthetic only\n'
    lock['protocol_sha256'] = e.sha(protocol)
    (stage / 'PROSPECTIVE_E672.md').write_bytes(protocol)
    lock_bytes = e.encoded(lock)
    (stage / 'SOURCE_LOCK_E672.json').write_bytes(lock_bytes)
    original = (HERE / 'census_e672.py').read_text()
    assert original.count(e.LOCK_SHA256) == 1
    (stage / 'census_e672.py').write_text(original.replace(e.LOCK_SHA256, e.sha(lock_bytes)))
    stage_bytes = ''.join(f'{e.sha(path.read_bytes())}  {path.name}\n' for path in sorted(stage.iterdir())).encode()
    (stage / 'E672_STAGE.sha256').write_bytes(stage_bytes)
    stage_pin = e.sha(stage_bytes)
    archive = make_archive(root / 'good', lock, payloads)
    archive_pin = e.sha(archive.read_bytes())

    def cli(scope, path, *, a=archive, archive_sha=archive_pin, parent=None, parent_pin=None):
        opts = ['--archive', str(a), '--archive-sha256', archive_sha, '--stage-sha256', stage_pin,
                '--scope', scope, '--output', str(path)]
        if parent is not None:
            opts += ['--commissioning-receipt', str(parent), '--commissioning-sha256', parent_pin]
        return subprocess.run([sys.executable, '-B', str(stage / 'census_e672.py'), *opts],
                              cwd=stage, capture_output=True, check=False)

    commission = root / 'commission.safe.json'
    first = cli('commissioning', commission)
    assert first.returncode == 0, first.stderr
    fit = json.loads(commission.read_bytes())
    assert fit['passed'] is True and set(fit['eligible_metrics']) == {'fit'}
    assert fit['eligible_metrics']['fit']['strong_gadget_components'] == 24
    assert fit['assessment_annotation_semantics_opened'] is False
    assert fit['bank_annotation_rows_routed_by_filename_only'] == 1 and not fit['publisher_subset_files_opened']
    assert commission.stat().st_mode & 0o777 == 0o600
    fit_pin = e.sha(commission.read_bytes())
    final_path = root / 'capacity.safe.json'
    second = cli('project-capacity', final_path, parent=commission, parent_pin=fit_pin)
    assert second.returncode == 0, second.stderr
    final = json.loads(final_path.read_bytes())
    assert final['passed'] is True and final['assessment_annotation_semantics_opened'] is True
    assert [final['eligible_metrics'][r]['strong_gadget_components'] for r in e.ROLES] == [24, 8, 27]
    assert final['commissioning_receipt_sha256'] == fit_pin

    absent = root / 'absent.safe.json'
    assert cli('project-capacity', absent, a=root/'absent.zip').stderr == b'e672-commissioning-receipt-required\n'
    assert cli('project-capacity', absent, parent=commission, parent_pin='0'*64).stderr == b'e672-input-digest\n'
    wrong = root / 'wrong.safe.json'
    wrong.write_bytes(e.encoded({**fit, 'bank_tables_opened': True}))
    assert (cli('project-capacity', absent, parent=wrong, parent_pin=e.sha(wrong.read_bytes())).stderr
            == b'e672-exact-commissioning-replay\n')
    assert cli('commissioning', absent, archive_sha='0'*64).stderr == b'e672-archive-digest\n'
    for modifier, failure in [('corrupt', b'e672-exact-git-blob\n'), ('duplicate', b'e672-zip-duplicate-member\n')]:
        tampered = make_archive(root / modifier, lock, payloads, **{modifier: True})
        assert cli('commissioning', absent, a=tampered, archive_sha=e.sha(tampered.read_bytes())).stderr == failure
    assert not absent.exists()

    with zipfile.ZipFile(archive) as zip_file:
        gov, bank = e.lineage(lock)
        tables, items, _ = e.read_source(e.Archive(zip_file, lock), gov, bank)
    groups, _ = e.graph(tables, items, gov, e.FIT_COUNTS)
    a, b = groups['fit'][0][0], groups['assessment'][0][0]
    items[b].append(items[a][0])
    updated, rejected = e.graph(tables, items, gov, e.FIT_COUNTS)
    assert any(set(group) == {a, b} for group in rejected)
    assert [len(updated[k]) for k in e.ROLES] == [23, 8, 26]


if __name__ == '__main__':
    rectangles = geometry_fixture()
    with TemporaryDirectory() as temporary:
        integration(Path(temporary))
    print(json.dumps({'e672_generated_only': True, 'exact_rectangles': rectangles,
                      'generated_government_groups': 59, 'strong_role_counts': [24, 8, 27],
                      'complete_cli_custody_and_adverse_inputs_passed': True}, sort_keys=True))
