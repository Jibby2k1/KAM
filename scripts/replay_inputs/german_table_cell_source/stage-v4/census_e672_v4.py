#!/usr/bin/env python3
"""Owner-local E672 CSV framing amendment with exact v2 concordance custody."""

import argparse
from collections import defaultdict
import csv
import io
import os
from pathlib import Path
import re
import stat
import zipfile

import census_e672 as original
import census_e672_v2 as table_parser

HERE = Path(__file__).resolve().parent
STUDY = 'kam-e672-german-table-annotation-framing-v4'
LOCK_SHA = 'ba889db8c3305acd8a425b1454ad81aafd091e21125a3f7e30b45cefd24f9eb0'
LEDGER = 'dataset/training.csv'


def lock_document():
    raw = HERE.joinpath('FRAMING_LOCK_E672_V4.json').read_bytes()
    lock = original.exact_object(raw, LOCK_SHA)
    original.require(lock['study'] == STUDY and
                     original.sha(HERE.joinpath('FRAMING_E672_V4.md').read_bytes()) == lock['protocol_sha256'],
                     'v4-framing-protocol')
    return lock


def decode_inner(text, *, strict):
    return list(csv.reader(io.StringIO(text, newline=''), delimiter=',', strict=strict))


def table_link(value, exact_filenames):
    original.require(value in exact_filenames, 'v4-annotation-file-link')
    return exact_filenames[value]


def malformed_link(scalar, columns, exact_filenames, id_links):
    """Read only routing fields from an otherwise excluded, malformed scalar."""
    loose = decode_inner(scalar, strict=False)
    width = max(columns.values()) + 1
    original.require(len(loose) == 1 and len(loose[0]) == width, 'v4-unbound-malformed-annotation')
    row = loose[0]
    q = columns['question']
    left_fields = scalar.split(',', q)
    original.require(len(left_fields) == q + 1 and all(
        value and raw in {value, '"' + value + '"'} and not any(c in value for c in ',"\r\n')
        for raw, value in zip(left_fields[:q], row[:q], strict=True)), 'v4-malformed-prefix-link')
    uid = row[columns['id']]
    link = row[columns['table_file']]
    filename = table_link(link, exact_filenames)
    known_field_pattern = re.compile(r'(?<=,)(?:"([^"\r\n,]+)"|([^"\r\n,]+))(?=,)')
    candidates = [a or b for a, b in known_field_pattern.findall(scalar) if (a or b) in exact_filenames]
    original.require(candidates == [link] and id_links.get(uid) == {filename},
                     'v4-ambiguous-malformed-table-link')
    return filename


def decode_ledger(raw, government, bank, lock):
    try:
        outer = original.csv_rows(raw, ',')
    except (csv.Error, UnicodeError):
        raise original.Stop('v4-outer-annotation-grammar') from None
    original.require(outer and outer[0] in lock['outer_headers'], 'v4-exact-outer-header')
    original.require(len(outer) == lock['outer_annotation_rows'] + 1 and
                     all(len(row) == 1 and row[0] for row in outer[1:]), 'v4-exact-outer-framing')
    header = outer[0]
    columns = {name: index for index, name in enumerate(header) if name}
    known_names = set(government) | set(bank)
    filenames = {prefix + name: name for prefix in lock['table_file_prefixes'] for name in known_names}
    rows = []
    malformed = []
    id_links = defaultdict(set)
    counts = {'outer_single_scalar_rows': len(outer) - 1, 'strict_inner_gov_rows': 0,
              'strict_inner_bank_rows': 0, 'strict_inner_rejected_rows': 0,
              'rejected_rows_linked_by_three_checks': 0, 'rejected_gov_rows': 0, 'rejected_bank_rows': 0}
    for (scalar,) in outer[1:]:
        try:
            record = decode_inner(scalar, strict=True)
        except csv.Error:
            malformed.append(scalar)
            continue
        original.require(len(record) == 1 and len(record[0]) == len(header), 'v4-exact-inner-row-shape')
        row = record[0]
        filename = table_link(row[columns['table_file']], filenames)
        identifier = row[columns['id']]
        original.require(bool(identifier), 'v4-missing-publisher-table-id')
        id_links[identifier].add(filename)
        row[columns['table_file']] = filename
        counts['strict_inner_gov_rows' if filename in government else 'strict_inner_bank_rows'] += 1
        rows.append(row)
    counts['strict_inner_rejected_rows'] = len(malformed)
    original.require(counts['strict_inner_rejected_rows'] == lock['strict_inner_rejected_rows'] and
                     len(rows) == lock['strict_inner_valid_rows'], 'v4-exact-framing-census')
    for field in ('strict_inner_gov_rows', 'strict_inner_bank_rows'):
        if field in lock:
            original.require(counts[field] == lock[field], 'v4-exact-strict-row-scope')
    quarantined = set()
    for scalar in malformed:
        filename = malformed_link(scalar, columns, filenames, id_links)
        if filename in government:
            quarantined.add(filename)
            counts['rejected_gov_rows'] += 1
        else:
            counts['rejected_bank_rows'] += 1
        counts['rejected_rows_linked_by_three_checks'] += 1
    counts['gov_tables_with_rejected_rows'] = len(quarantined)
    if 'rejected_gov_rows' in lock:
        original.require(counts['rejected_gov_rows'] == lock['rejected_gov_rows'] and
                         counts['rejected_bank_rows'] == lock['rejected_bank_rows'], 'v4-exact-rejected-row-scope')
    canonical = io.StringIO(newline='')
    csv.writer(canonical, delimiter=',', lineterminator='\r\n').writerows([header, *rows])
    replay = canonical.getvalue().encode('utf-8')
    original.require(original.csv_rows(replay, ',') == [header, *rows], 'v4-canonical-ledger-roundtrip')
    return replay, quarantined, counts


class FramedArchive(table_parser.MatrixArchive):
    def __init__(self, archive, tables, ledger):
        super().__init__(archive, tables)
        self.ledger = ledger

    def read(self, path):
        if path == LEDGER:
            original.require(path in self.reads, 'v4-ledger-original-pin-before-projection')
            return self.ledger
        return super().read(path)


def quarantine_ledger_components(within, excluded, bad):
    linked = sum(bool(set(group) & bad) for group in excluded)
    new = []
    keep = {role: [] for role in original.ROLES}
    for role, groups in within.items():
        for group in groups:
            if set(group) & bad:
                new.append(group)
            else:
                keep[role].append(group)
    return keep, excluded + new, {'malformed_ledger_components_already_excluded': linked,
                                  'malformed_ledger_components_newly_excluded': len(new),
                                  'malformed_ledger_tables_newly_excluded': sum(map(len, new))}


def legacy_v2_receipt(compat, stage, canary, counts):
    return {'study': table_parser.STUDY, 'compatibility_lock_sha256': table_parser.LOCK_PIN,
            'compatibility_protocol_sha256': compat['compatibility_protocol_sha256'],
            'v1_stage_sha256': compat['parent_stage_sha256'], 'v1_stop': compat['parent_stop'],
            'stage_manifest_sha256': stage, 'publisher_parser_canary': canary,
            'scope': 'concordance-only', 'archive_sha256': compat['archive_sha256'],
            'publisher_table_parser_counts': counts, 'annotations_opened': False, 'bank_tables_opened': False,
            'publisher_subset_files_opened': False, 'individual_rows_emitted': False}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage-sha256', required=True)
    cli.add_argument('--java', type=Path, required=True)
    cli.add_argument('--jars', type=Path, required=True)
    cli.add_argument('--archive', type=Path, required=True)
    cli.add_argument('--v2-concordance-receipt', type=Path, required=True)
    cli.add_argument('--scope', choices=('framing-only', 'commissioning', 'project-capacity'), required=True)
    cli.add_argument('--commissioning-receipt', type=Path)
    cli.add_argument('--commissioning-sha256')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        original.check_stage(HERE, args.stage_sha256)
        framing = lock_document()
        compat = table_parser.compatibility_lock()
        lock = original.exact_object((HERE / 'SOURCE_LOCK_E672.json').read_bytes(), original.LOCK_SHA256)
        original.require(original.sha((HERE / 'PROSPECTIVE_E672.md').read_bytes()) == lock['protocol_sha256']
                         == compat['parent_protocol_sha256'], 'v4-original-prospective-pin')
        old = original.exact_object(args.v2_concordance_receipt.read_bytes(), framing['v2_concordance_sha256'])
        original.require(old['study'] == table_parser.STUDY and old['scope'] == 'concordance-only'
                         and old['stage_manifest_sha256'] == framing['v2_stage_manifest_sha256']
                         and old['archive_sha256'] == compat['archive_sha256'] and old['annotations_opened'] is False,
                         'v4-v2-concordance-authorization')
        previous = None
        if args.scope == 'project-capacity':
            original.require(args.commissioning_receipt is not None, 'v4-commissioning-parent-required')
            previous = original.exact_object(args.commissioning_receipt.read_bytes(), args.commissioning_sha256)
            original.require(previous['study'] == STUDY and previous['scope'] == 'commissioning'
                             and previous['passed'] is True and previous['archive_sha256'] == compat['archive_sha256']
                             and previous['stage_manifest_sha256'] == args.stage_sha256, 'v4-commissioning-authorization')
        else:
            original.require(args.commissioning_receipt is None and args.commissioning_sha256 is None,
                             'v4-unrequested-commissioning-parent')
        original.require(not args.output.exists() and args.output.parent.is_dir(), 'v4-output-path')
        author = table_parser.AuthorParser(args.java, args.jars, compat)
        canary = table_parser.physical_fixture(author)
        with args.archive.open('rb') as f:
            mode = os.fstat(f.fileno()).st_mode
            original.require(stat.S_ISREG(mode) and not (mode & 0o077), 'v4-owner-only-archive')
            body = f.read(compat['archive_bytes'] + 1)
        original.require(len(body) == compat['archive_bytes'] and original.sha(body) == compat['archive_sha256'],
                         'v4-exact-captured-archive')
        government, bank = original.lineage(lock)
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            archive = original.Archive(z, lock)
            raw = {name: archive.read(original.PREFIX + name) for name in sorted(government)}
            authoritative, alternate, counts = table_parser.compare_tables(raw, author)
            replay = legacy_v2_receipt(compat, framing['v2_stage_manifest_sha256'], canary, counts)
            original.require(replay == old, 'v4-exact-v2-concordance-replay')
            ledger, bad, lost = decode_ledger(archive.read(LEDGER), government, bank, framing)
            overlay = {'study': STUDY, 'stage_manifest_sha256': args.stage_sha256, 'framing_lock_sha256': LOCK_SHA,
                       'framing_protocol_sha256': framing['protocol_sha256'], 'v2_commissioning_stop': framing['v2_stop'],
                       'v3_stage_manifest_sha256': framing['v3_stage_manifest_sha256'],
                       'v3_framing_stop': framing['v3_stop'],
                       'v2_concordance_sha256': framing['v2_concordance_sha256'],
                       'v2_stage_manifest_sha256': framing['v2_stage_manifest_sha256'],
                       'publisher_parser_canary': canary, 'publisher_table_parser_counts': counts,
                       'ledger_framing': lost, 'malformed_annotation_labels_interpreted': False,
                       'malformed_annotation_questions_used_for_graph': False}
            if args.scope == 'framing-only':
                table_parser.write_safe(args.output, {**overlay, 'scope': args.scope,
                                                        'archive_sha256': compat['archive_sha256'],
                                                        'annotation_coordinate_or_value_semantics_interpreted': False})
                return
            tables, items, source = original.read_source(FramedArchive(archive, authoritative, ledger), government, bank)
        within, quarantine, agreement = table_parser.graph_with_concordance(
            tables, items, government, alternate, original.FIT_COUNTS)
        within, quarantine, malformed_graph = quarantine_ledger_components(within, quarantine, bad)
        source['publisher_annotation_rows_strictly_parsed'] = source.pop('publisher_annotation_rows')
        source['publisher_annotation_rows'] = lost['outer_single_scalar_rows']
        parts = (within, quarantine, tables, items, source)
        overlay = {**overlay, **agreement, **malformed_graph}
        if previous is not None:
            first = original.receipt(lock, compat['archive_sha256'], 'commissioning', *parts)
            original.require({**first, **overlay} == previous, 'v4-exact-commissioning-replay')
        final = original.receipt(lock, compat['archive_sha256'], args.scope, *parts)
        if previous is not None:
            final['commissioning_receipt_sha256'] = args.commissioning_sha256
        table_parser.write_safe(args.output, {**final, **overlay})
    except (original.Stop, OSError, ValueError, TypeError, KeyError, csv.Error, zipfile.BadZipFile) as exc:
        raise SystemExit('e672-' + (str(exc) if isinstance(exc, original.Stop) else 'v4-source-runtime-stop')) from None


if __name__ == '__main__':
    main()
