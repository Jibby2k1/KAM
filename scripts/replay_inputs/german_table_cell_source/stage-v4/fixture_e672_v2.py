#!/usr/bin/env python3
"""Generated-only checks against actual OpenCSV and all owner CLI phases."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import census_e672 as e
import census_e672_v2 as v2
from fixture_e672 import csv_bytes, make_archive


def check_alias_quarantine():
    banks = {name: [['Row', f'Col{j}'], ['a', str(j)]] for j, name in enumerate(('a', 'b', 'c'), 1)}
    families = {'a': '99991', 'b': '99992', 'c': '99993'}
    native, _ = e.graph(banks, {}, families, (1, 1))
    fit = native['fit'][0][0]
    held = native['assessment'][0][0]
    active, quarantine, audit = v2.graph_with_concordance(banks, {}, families, {fit: banks[held]}, (1, 1))
    assert quarantine == [sorted((fit, held))] and not active['fit'] and not active['assessment']
    assert audit == {'ambiguous_parser_components': 1, 'ambiguous_parser_component_tables': 2,
                     'cross_role_components_before_parser_quarantine': 1}


def cli_fixture(place, java, jars):
    here = v2.HERE
    left = e.exact_object((here / 'SOURCE_LOCK_E672.json').read_bytes(), e.LOCK_SHA256)
    right = v2.compatibility_lock()
    payload = {'LICENSE': b'synthetic fixture', 'dataset/tables/mock.csv': b'\xff',
               'dataset/test_data.csv': b'\xff', 'dataset/training_sustainability.csv': b'\xff'}
    rows = [e.BASE_HEADER]
    for i in range(1, 60):
        tag = f'{90000 + i:05d}'
        table = f'{tag}-0001.csv'
        bank = [['Ort', 'Energie', 'Wasser'], ['Nord', str(20 * i + 1), str(20 * i + 2)],
                ['Süd', str(20 * i + 3), str(20 * i + 4)]]
        raw = csv_bytes(bank, ';')
        if i == 1:
            raw = raw.replace(b'Ort;', b'"Ort"x;', 1)
        if i == 2:
            raw = raw.replace(b'Ort;', b'O\\rt;', 1)
        payload[e.PREFIX + table] = raw
        rows.extend([[tag, '0', '0', f'Nord Energie für Fall {tag}?', table, "[('0,1')]", bank[1][1]],
                     [tag, '1', '0', f'Süd Wasser für Fall {tag}?', table, "[('1,2')]", bank[2][2]]])
    payload['dataset/training.csv'] = csv_bytes(rows, ',')
    left.update(commit='e' * 40, government_tables=59, government_family_count=59, bank_tables=1,
                objects={k: {'bytes': len(v), 'git_blob_sha1': e.blob_sha(v)} for k, v in payload.items()})
    archive = make_archive(place / 'source', left, payload)
    original = archive.read_bytes()
    right.update(archive_sha256=e.sha(original), archive_bytes=len(original),
                 strict_valid_expected=58, strict_quote_rejected_expected=1)
    stage = place / 'mock-stage'
    (stage / 'upstream').mkdir(parents=True)
    for name in ('PROSPECTIVE_E672.md', 'COMPATIBILITY_E672_V2.md', 'E672PublisherCSV.java', 'upstream/pom.xml'):
        (stage / name).write_bytes((here / name).read_bytes())
    for name, source, pin, replacement in (
            ('SOURCE_LOCK_E672.json', 'census_e672.py', e.LOCK_SHA256, left),
            ('COMPATIBILITY_LOCK_E672_V2.json', 'census_e672_v2.py', v2.LOCK_PIN, right)):
        b = e.encoded(replacement)
        (stage / name).write_bytes(b)
        (stage / source).write_text((here / source).read_text().replace(pin, e.sha(b)))
    manifest = ''.join(f'{e.sha(p.read_bytes())}  {p.relative_to(stage).as_posix()}\n'
                       for p in sorted(stage.rglob('*')) if p.is_file()).encode()
    (stage / 'E672_STAGE.sha256').write_bytes(manifest)
    base = [sys.executable, '-B', str(stage/'census_e672_v2.py'), '--stage-sha256', e.sha(manifest),
            '--java', str(java), '--jars', str(jars), '--archive', str(archive)]

    def runner(scope, target, extra=()):
        return subprocess.run(base + ['--scope', scope, '--output', str(target), *extra], check=False,
                              capture_output=True)

    missing = place / 'none.safe.json'
    assert runner('commissioning', missing).stderr == b'e672-v2-concordance-parent-required\n'
    parser = place / 'parser.safe.json'
    first = runner('concordance-only', parser)
    assert first.returncode == 0 and first.stdout == b'', first.stderr
    parser_pin = e.sha(parser.read_bytes())
    parser_args = ('--concordance-receipt', str(parser), '--concordance-sha256', parser_pin)
    parser_card = e.exact_object(parser.read_bytes(), parser_pin)
    assert parser_card['annotations_opened'] is False
    assert parser_card['publisher_table_parser_counts'] == {
        'total': 59, 'strict_valid': 58, 'strict_quote_rejected': 1, 'strict_valid_equal': 57,
        'strict_valid_disagreement': 1, 'strict_invalid_authoritative': 1, 'canonical_roundtrip_exact': 59}
    tampered = place / 'tampered.safe.json'
    tampered.write_bytes(e.encoded({**parser_card, 'extra': True}))
    options = ('--concordance-receipt', str(tampered), '--concordance-sha256', e.sha(tampered.read_bytes()))
    assert runner('commissioning', missing, options).stderr == b'e672-v2-exact-concordance-replay\n'
    commission = place / 'commissioning.safe.json'
    second = runner('commissioning', commission, parser_args)
    assert second.returncode == 0, second.stderr
    cpin = e.sha(commission.read_bytes())
    card = e.exact_object(commission.read_bytes(), cpin)
    assert card['passed'] and card['ambiguous_parser_components'] == 1
    target = place / 'capacity.safe.json'
    third = runner('project-capacity', target, (*parser_args, '--commissioning-receipt', str(commission),
                                               '--commissioning-sha256', cpin))
    assert third.returncode == 0, third.stderr
    full = e.exact_object(target.read_bytes(), e.sha(target.read_bytes()))
    assert full['passed'] and full['assessment_annotation_semantics_opened']
    assert sum(row['strong_gadget_components'] for row in full['eligible_metrics'].values()) == 58
    assert not missing.exists()
    return parser_card['publisher_table_parser_counts']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--java', type=Path, required=True)
    cli.add_argument('--jars', type=Path, required=True)
    args = cli.parse_args()
    check_alias_quarantine()
    parser = v2.AuthorParser(args.java, args.jars, v2.compatibility_lock())
    status = v2.physical_fixture(parser)
    with TemporaryDirectory() as root:
        counts = cli_fixture(Path(root), args.java, args.jars)
    sys.stdout.buffer.write(e.encoded({'generated_only': True, 'generated_counts': counts,
                                      'author_parser': status, 'all_cli_custody_checks_exact': True,
                                      'independent_alias_quarantine': True}))
