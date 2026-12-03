#!/usr/bin/env python3
"""Generated E672 ledger fixtures and owner-only CLI custody replay."""

import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import census_e672 as first
import census_e672_v2 as second
import census_e672_v4 as fourth
from fixture_e672 import csv_bytes, make_archive

HERE = Path(__file__).resolve().parent


def scalar(row):
    stream = io.StringIO(newline='')
    csv.writer(stream).writerow(row)
    return stream.getvalue().removesuffix('\r\n')


def wrapped(header, inners):
    return csv_bytes([header, *([line] for line in inners)], ',')


def malformed(uid, file, text, prefix=''):
    return f'{prefix}{uid},0,0,"{text}"tail,tables/{file},"[(0,1)]",42'


def framer_fixture():
    header = first.BASE_HEADER
    gov = {'99991-0001.csv': '99991', '99992-0001.csv': '99992'}
    bank = {'Bank.csv'}
    n1, n2 = list(gov)
    good = [scalar([uid, '0', '0', 'Q, "a"\ncontinues?', 'tables/' + name, '[(0,1)]', '2,3'])
            for uid, name in (('A', n1), ('B', n2), ('C', 'Bank.csv'))]
    lock = {'outer_headers': [header], 'outer_annotation_rows': 5, 'table_file_prefixes': ['tables/'],
            'strict_inner_valid_rows': 3,
            'strict_inner_gov_rows': 2, 'strict_inner_bank_rows': 1, 'strict_inner_rejected_rows': 2,
            'rejected_gov_rows': 1, 'rejected_bank_rows': 1}
    malformed_rows = [malformed('A', n1, 'wrong'), malformed('C', 'Bank.csv', 'malformed')]
    out, bad, counts = fourth.decode_ledger(wrapped(header, good + malformed_rows), gov, bank, lock)
    assert bad == {n1} and counts['rejected_rows_linked_by_three_checks'] == 2
    assert counts['strict_inner_gov_rows'] == 2 and counts['strict_inner_bank_rows'] == 1
    parsed_expected = [fourth.decode_inner(x, strict=True)[0] for x in good]
    for row in parsed_expected:
        row[4] = row[4].removeprefix('tables/')
    assert first.csv_rows(out, ',') == [header, *parsed_expected]

    def must_stop(rows, code):
        try:
            fourth.decode_ledger(wrapped(header, rows), gov, bank, lock)
        except first.Stop as error:
            assert str(error) == code, error
        else:
            raise AssertionError(code)

    must_stop([*good, malformed('B', n1, 'wrong'), malformed_rows[1]], 'v4-ambiguous-malformed-table-link')
    must_stop([*good, malformed('A', n1, f'wrong,tables/{n2},ques'), malformed_rows[1]],
              'v4-ambiguous-malformed-table-link')
    must_stop([*good, malformed('unknown', n1, 'wrong'), malformed_rows[1]], 'v4-ambiguous-malformed-table-link')
    must_stop(good + malformed_rows[:1], 'v4-exact-outer-framing')
    with_index = ['', *[key for key in header if key != 'position']]
    bare = [good[0].replace('tables/', '', 1), *good[1:], *malformed_rows]
    must_stop(bare, 'v4-annotation-file-link')
    try:
        fourth.decode_ledger(wrapped(with_index, good + malformed_rows), gov, bank, lock)
    except first.Stop as error:
        assert str(error) == 'v4-exact-outer-header'
    else:
        raise AssertionError('Unexpected index-column dialect')
    return counts


def create_stage(stage, first_lock, second_lock, fourth_lock=None):
    (stage / 'upstream').mkdir(parents=True)
    for name in ('PROSPECTIVE_E672.md', 'COMPATIBILITY_E672_V2.md', 'E672PublisherCSV.java', 'upstream/pom.xml'):
        (stage / name).write_bytes((HERE / name).read_bytes())
    entries = [
        ('SOURCE_LOCK_E672.json', 'census_e672.py', first.LOCK_SHA256, first_lock),
        ('COMPATIBILITY_LOCK_E672_V2.json', 'census_e672_v2.py', second.LOCK_PIN, second_lock),
    ]
    if fourth_lock is not None:
        (stage / 'FRAMING_E672_V4.md').write_bytes((HERE / 'FRAMING_E672_V4.md').read_bytes())
        entries.append(('FRAMING_LOCK_E672_V4.json', 'census_e672_v4.py', fourth.LOCK_SHA, fourth_lock))
    for name, code, pin, replacement in entries:
        b = first.encoded(replacement)
        (stage / name).write_bytes(b)
        source = (HERE / code).read_text()
        assert source.count(pin) == 1
        (stage / code).write_text(source.replace(pin, first.sha(b)))
    manifest = ''.join(f'{first.sha(p.read_bytes())}  {p.relative_to(stage).as_posix()}\n'
                       for p in sorted(stage.rglob('*')) if p.is_file()).encode()
    (stage / 'E672_STAGE.sha256').write_bytes(manifest)
    return first.sha(manifest)


def integrated_fixture(place, java, jars):
    lock = first.exact_object((HERE / 'SOURCE_LOCK_E672.json').read_bytes(), first.LOCK_SHA256)
    v2 = second.compatibility_lock()
    v3 = fourth.lock_document()
    payload = {'LICENSE': b'synthetic', 'dataset/tables/Bank.csv': b'\xff leave unopened',
               'dataset/test_data.csv': b'\xff leave unopened', 'dataset/training_sustainability.csv': b'\xff'}
    inner = []
    for i in range(1, 60):
        tag = f'{90000+i:05d}'
        table = f'{tag}-0001.csv'
        bank = [['Ort', 'Energie', 'Wasser'], ['Nord', str(i*20+1), str(i*20+2)],
                ['Süd', str(i*20+3), str(i*20+4)]]
        payload[first.PREFIX + table] = csv_bytes(bank, ';')
        inner.extend([scalar([tag, '0', '0', f'Nord Energie {tag}?', 'tables/' + table, '[(0,1)]', bank[1][1]]),
                      scalar([tag, '1', '0', f'Süd Wasser {tag}?', 'tables/' + table, '[(1,2)]', bank[2][2]])])
    inner += [scalar(['B', '0', '0', 'bank prompt', 'tables/Bank.csv', '[(0,1)]', 'excluded']),
              malformed('90001', '90001-0001.csv', 'x'), malformed('90002', '90002-0001.csv', 'y')]
    payload[fourth.LEDGER] = wrapped(first.BASE_HEADER, inner)
    lock.update(commit='d'*40, government_tables=59, government_family_count=59, bank_tables=1,
                objects={key: {'bytes': len(raw), 'git_blob_sha1': first.blob_sha(raw)} for key, raw in payload.items()})
    archive = make_archive(place / 'archive', lock, payload)
    raw = archive.read_bytes()
    v2.update(archive_sha256=first.sha(raw), archive_bytes=len(raw), strict_valid_expected=59, strict_quote_rejected_expected=0)
    v2_stage = place / 'stage-v2'
    v2_pin = create_stage(v2_stage, lock, v2)
    old_path = place / 'v2-concordance.safe.json'

    def invoke(stage, module, stage_pin, scope, output, more=()):
        return subprocess.run([sys.executable, '-B', str(stage / module), '--stage-sha256', stage_pin,
                               '--java', str(java), '--jars', str(jars), '--archive', str(archive),
                               '--scope', scope, '--output', str(output), *more], cwd=stage,
                              capture_output=True, check=False)

    assert invoke(v2_stage, 'census_e672_v2.py', v2_pin, 'concordance-only', old_path).returncode == 0
    v3.update(v2_stage_manifest_sha256=v2_pin, v2_concordance_sha256=first.sha(old_path.read_bytes()),
              outer_headers=[first.BASE_HEADER], outer_annotation_rows=121, table_file_prefixes=['tables/'],
              strict_inner_valid_rows=119,
              strict_inner_gov_rows=118, strict_inner_bank_rows=1, strict_inner_rejected_rows=2,
              rejected_gov_rows=2, rejected_bank_rows=0)
    v4_stage = place / 'stage-v4'
    v4_pin = create_stage(v4_stage, lock, v2, v3)
    supplied_old = ('--v2-concordance-receipt', str(old_path))
    malformed_path = place / 'old-altered.safe.json'
    malformed_path.write_bytes(old_path.read_bytes() + b' ')
    missing = place / 'missing.safe.json'
    denied = invoke(v4_stage, 'census_e672_v4.py', v4_pin, 'commissioning', missing,
                    ('--v2-concordance-receipt', str(malformed_path)))
    assert denied.stderr == b'e672-input-digest\n' and not missing.exists()
    frame_path = place / 'frame.safe.json'
    frame = invoke(v4_stage, 'census_e672_v4.py', v4_pin, 'framing-only', frame_path, supplied_old)
    assert frame.returncode == 0 and frame.stdout == b'', frame.stderr
    first_counts = json.loads(frame_path.read_bytes())
    assert not first_counts['annotation_coordinate_or_value_semantics_interpreted']
    commission_path = place / 'commission.safe.json'
    commission = invoke(v4_stage, 'census_e672_v4.py', v4_pin, 'commissioning', commission_path, supplied_old)
    assert commission.returncode == 0, commission.stderr
    commission_card = json.loads(commission_path.read_bytes())
    assert commission_card['malformed_ledger_components_newly_excluded'] == 2 and commission_card['passed']
    capacity_path = place / 'capacity.safe.json'
    opts = (*supplied_old, '--commissioning-receipt', str(commission_path), '--commissioning-sha256',
            first.sha(commission_path.read_bytes()))
    capacity = invoke(v4_stage, 'census_e672_v4.py', v4_pin, 'project-capacity', capacity_path, opts)
    assert capacity.returncode == 0, capacity.stderr
    capacity_card = json.loads(capacity_path.read_bytes())
    assert capacity_card['passed'] and not capacity_card['malformed_annotation_labels_interpreted']
    assert sum(x['strong_gadget_components'] for x in capacity_card['eligible_metrics'].values()) == 57
    return capacity_card['ledger_framing']


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--java', type=Path, required=True)
    args.add_argument('--jars', type=Path, required=True)
    cfg = args.parse_args()
    small = framer_fixture()
    with TemporaryDirectory() as root:
        exact = integrated_fixture(Path(root), cfg.java, cfg.jars)
    sys.stdout.buffer.write(first.encoded({'generated_only': True, 'framing_fixture': small,
                                           'all_abi_custody_checks_exact': True, 'generated_role_graph': exact}))
