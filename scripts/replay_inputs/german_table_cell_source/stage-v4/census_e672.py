#!/usr/bin/env python3
"""Local, count-only qualification of an exact GermanTQAdataset release."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import unicodedata
import zipfile

STUDY = 'kam-e672-german-table-field-source-v1'
LOCK_SHA256 = 'aaab1644ac6546b886234d9a187e8e3ce0ebf8dd1a3049817c3598326167b43d'
PATTERN = re.compile(r'([0-9]{5})-[0-9]{4}\.csv\Z')
PREFIX = 'dataset/tables/'
ROLES = ('fit', 'tuning', 'assessment')
FIT_COUNTS = (24, 8)
FLOORS = {'fit': (12, 8), 'tuning': (4, 2), 'assessment': (16, 8)}
COMMISSION = (8, 4)
BASE_HEADER = ['id', 'annotator', 'position', 'question', 'table_file',
               'answer_coordinates', 'answer_text']
MISSING = {'', '-', '–', '—', '...', 'na', 'n/a', 'unnamed'}
NUMERIC = re.compile(r'[+\-−]?(?:[0-9]+|[0-9]{1,3}(?:[ .][0-9]{3})+)(?:,[0-9]+)?(?: ?[%€])?\Z')


class Stop(Exception):
    pass


def require(test, code):
    if not test:
        raise Stop(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def blob_sha(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode('ascii') + raw).hexdigest()


def encoded(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode()


def exact_object(raw, pin):
    require(re.fullmatch(r'[0-9a-f]{64}', pin or '') and sha(raw) == pin, 'input-digest')
    return json.loads(raw)


def check_stage(directory, pin):
    manifest = directory.joinpath('E672_STAGE.sha256').read_bytes()
    require(sha(manifest) == pin, 'stage-manifest-digest')
    seen = set()
    for line in manifest.decode('ascii').splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  ([A-Za-z0-9_.\-/]+)', line)
        require(match is not None, 'stage-manifest-shape')
        expected, name = match.groups()
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts and name not in seen,
                'stage-manifest-path')
        require(sha(directory.joinpath(path).read_bytes()) == expected, 'stage-member-digest')
        seen.add(name)
    require({'SOURCE_LOCK_E672.json', 'PROSPECTIVE_E672.md', 'census_e672.py'} <= seen,
            'stage-required-members')


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def echo(value, question):
    return bool(re.search(r'(?<!\w)' + re.escape(value) + r'(?!\w)', question))


def valid_header(labels):
    return all(label not in MISSING for label in labels) and len(set(labels)) == len(labels)


def csv_rows(raw, delimiter):
    text = raw.decode('utf-8-sig', errors='strict')
    require('\x00' not in text, 'null-csv-byte')
    return list(csv.reader(io.StringIO(text, newline=''), delimiter=delimiter, strict=True))


def lineage(lock):
    government = {}
    bank = set()
    for path in lock['objects']:
        if not path.startswith(PREFIX):
            continue
        basename = path.removeprefix(PREFIX)
        require('/' not in basename and basename.endswith('.csv'), 'table-metadata-shape')
        match = PATTERN.fullmatch(basename)
        if match is None:
            bank.add(basename)
        else:
            government[basename] = match.group(1)
    require(len(government) == lock['government_tables'] and len(bank) == lock['bank_tables']
            and len(set(government.values())) == lock['government_family_count'], 'table-metadata-count')
    return government, bank


class Archive:
    def __init__(self, z, lock):
        self.zip = z
        self.objects = lock['objects']
        self.members = {}
        infos = z.infolist()
        root = 'GermanTQAdataset-' + lock['commit'] + '/'
        require(len(infos) <= lock['archive_member_cap'], 'zip-entry-cap')
        require(len({f.filename for f in infos}) == len(infos), 'zip-duplicate-member')
        for info in infos:
            name = info.filename
            require(name.startswith(root) and info.orig_filename == name and '\\' not in name
                    and not any(piece in {'.', '..'} for piece in name.split('/')), 'zip-member-name')
            if info.is_dir():
                require(info.file_size == 0, 'zip-directory-content')
                continue
            path = name.removeprefix(root)
            meta = self.objects.get(path)
            mode = stat.S_IFMT(info.external_attr >> 16)
            require(meta is not None and info.file_size == meta['bytes'] and not info.flag_bits & 1
                    and mode in {0, stat.S_IFREG}, 'zip-member-metadata')
            self.members[path] = info
        require(set(self.members) == set(self.objects), 'zip-file-tree')
        require(sum(x.file_size for x in self.members.values()) <= lock['uncompressed_max_bytes'],
                'zip-expanded-cap')
        self.reads = set()

    def read(self, path):
        raw = self.zip.read(self.members[path])
        expected = self.objects[path]
        require(len(raw) == expected['bytes'] and blob_sha(raw) == expected['git_blob_sha1'],
                'exact-git-blob')
        self.reads.add(path)
        return raw


def read_source(archive, government, bank):
    license_bytes = archive.read('LICENSE')
    lock = archive.objects['LICENSE']
    require(len(license_bytes) == lock['bytes'], 'license-bytes')
    tables = {name: csv_rows(archive.read(PREFIX + name), ';') for name in sorted(government)}
    notes = csv_rows(archive.read('dataset/training.csv'), ',')
    require(notes, 'empty-annotation-file')
    header = notes[0]
    core = header[1:] if header[:1] == [''] else header
    paper_header = [x for x in BASE_HEADER if x != 'position']
    require(core in (BASE_HEADER, paper_header), 'annotation-header')
    columns = {field: header.index(field) for field in core}
    items = defaultdict(list)
    gov_id_to_table = {}
    bank_rows = 0
    for row in notes[1:]:
        require(len(row) == len(header), 'annotation-row-width')
        name = row[columns['table_file']]
        if name in bank:
            bank_rows += 1
            continue
        require(name in government, 'annotation-table-link')
        q = norm(row[columns['question']])
        uid = row[columns['id']]
        require(q and uid and gov_id_to_table.setdefault(uid, name) == name, 'annotation-table-identity')
        position = row[columns['position']] if 'position' in columns else '0'
        items[name].append((q, position, row[columns['answer_coordinates']], row[columns['answer_text']]))
    require(archive.reads == {'LICENSE', 'dataset/training.csv'} | {PREFIX + n for n in government},
            'source-read-allowlist')
    return tables, items, {'publisher_annotation_rows': len(notes) - 1,
                           'government_annotation_rows': sum(map(len, items.values())),
                           'bank_annotation_rows_routed_by_filename_only': bank_rows,
                           'accessed_git_blobs': len(archive.reads)}


def graph(tables, items, family, fit_counts):
    prefixes = sorted(set(family.values()), key=lambda p: (sha(('kam-e672-family-split-v1|' + p).encode()), p))
    n_fit, n_tune = fit_counts
    family_role = dict(zip(prefixes, ['fit'] * n_fit + ['tuning'] * n_tune
                           + ['assessment'] * (len(prefixes) - n_fit - n_tune), strict=True))
    parent = {name: name for name in tables}

    def find(name):
        while name != parent[name]:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    seen = {}
    for name, table in sorted(tables.items()):
        identity = [('family', family[name]), ('full_bank', tuple(tuple(map(norm, r)) for r in table))]
        identity.extend(('question', item[0]) for item in items.get(name, ()))
        for key in identity:
            a, b = sorted((find(name), find(seen.setdefault(key, name))))
            parent[b] = a
    groups = defaultdict(list)
    for name in sorted(tables):
        groups[find(name)].append(name)
    within = {role: [] for role in ROLES}
    quarantine = []
    for group in groups.values():
        assigned = {family_role[family[name]] for name in group}
        if len(assigned) == 1:
            within[assigned.pop()].append(group)
        else:
            quarantine.append(group)
    return within, quarantine


def coordinate(value):
    # The author's Java writer produces [('row,column')]. Allow the same coordinate
    # serialized as one ordinary tuple in a list, or as the paper's one pair.
    for pattern in (r"\[\('([0-9]{1,6}),\s*([0-9]{1,6})'\)\]",
                    r"\[\(([0-9]{1,6}),\s*([0-9]{1,6})\)\]",
                    r"\['\(([0-9]{1,6}),\s*([0-9]{1,6})\)'\]",
                    r'\["\(([0-9]{1,6}),\s*([0-9]{1,6})\)"\]',
                    r"\(([0-9]{1,6}),\s*([0-9]{1,6})\)"):
        match = re.fullmatch(pattern, value.strip())
        if match:
            return tuple(map(int, match.groups()))
    return None


def count_table(table, notes):
    counts = Counter(questions=len(notes))
    if len(table) < 3 or len(table[0]) < 3 or len(set(map(len, table))) != 1:
        counts['unsupported_bank_shape_tables'] = 1
        return counts
    names, *rows = [tuple(map(norm, r)) for r in table]
    if not (valid_header(names[1:]) and valid_header([r[0] for r in rows])):
        counts['ambiguous_axis_headers_tables'] = 1
        return counts
    counts['clear_axis_headers_tables'] = 1
    frequencies = Counter(value for r in rows for value in r[1:])
    by_question = defaultdict(set)
    for q, position, raw, answer in notes:
        by_question[q].add((position, coordinate(raw), answer))
    counts['repeated_question_rows'] = len(notes) - len(by_question)
    accepted = []
    for q, variants in by_question.items():
        if len(variants) != 1:
            counts['inconsistent_question_labels'] += 1
            continue
        position, indices, answer = next(iter(variants))
        if position != '0' or indices is None:
            counts['unreadable_coordinate_or_turn'] += 1
            continue
        r, c = indices
        if r >= len(rows) or c >= len(names) or answer != table[r + 1][c]:
            counts['literal_answer_mismatch'] += 1
            continue
        counts['literal_coordinate_endpoints'] += 1
        value = rows[r][c]
        if c == 0 or value in MISSING or frequencies[value] != 1 or echo(value, q):
            counts['target_identity_or_echo_stop'] += 1
            continue
        kind = bool(NUMERIC.fullmatch(value))

        def rival(other):
            return other not in MISSING and other != value and bool(NUMERIC.fullmatch(other)) == kind

        if not any(rival(rows[r][j]) for j in range(1, len(names)) if j != c):
            counts['no_same_row_rival'] += 1
            continue
        if not any(rival(rows[i][c]) for i in range(len(rows)) if i != r):
            counts['no_same_column_rival'] += 1
            continue
        counts['both_axis_endpoints'] += 1
        row_literal = echo(rows[r][0], q)
        column_literal = echo(names[c], q)
        counts['both_axis_endpoints_neither_header_literal'] += not row_literal and not column_literal
        counts['both_axis_endpoints_both_headers_literal'] += row_literal and column_literal
        accepted.append((q, r, c, value, kind))
    for first, second in itertools.combinations(accepted, 2):
        q1, r1, c1, value1, kind1 = first
        q2, r2, c2, value2, kind2 = second
        if r1 == r2 or c1 == c2 or kind1 != kind2 or echo(value1, q2) or echo(value2, q1):
            continue
        four = {value1, value2, rows[r1][c2], rows[r2][c1]}
        if len(four) == 4 and not (four & MISSING) and all(bool(NUMERIC.fullmatch(v)) == kind1 for v in four):
            counts['strong_gadget_question_pairs'] += 1
    counts['both_axis_tables'] = int(bool(counts['both_axis_endpoints']))
    counts['strong_gadget_tables'] = int(bool(counts['strong_gadget_question_pairs']))
    return counts


FIELDS = ('questions', 'unsupported_bank_shape_tables', 'ambiguous_axis_headers_tables',
          'clear_axis_headers_tables', 'repeated_question_rows', 'inconsistent_question_labels',
          'unreadable_coordinate_or_turn', 'literal_answer_mismatch', 'literal_coordinate_endpoints',
          'target_identity_or_echo_stop', 'no_same_row_rival', 'no_same_column_rival',
          'both_axis_endpoints', 'both_axis_endpoints_neither_header_literal',
          'both_axis_endpoints_both_headers_literal', 'strong_gadget_question_pairs',
          'both_axis_tables', 'strong_gadget_tables',
          'both_axis_components', 'strong_gadget_components')


def count_role(groups, tables, items, floor):
    total = Counter()
    for group in groups:
        matches = Counter()
        for name in group:
            matches.update(count_table(tables[name], items.get(name, ())))
        total.update(matches)
        total['both_axis_components'] += bool(matches['both_axis_tables'])
        total['strong_gadget_components'] += bool(matches['strong_gadget_tables'])
    return {**{key: total[key] for key in FIELDS}, 'both_axis_component_floor': floor[0],
            'strong_gadget_component_floor': floor[1],
            'passed': total['both_axis_components'] >= floor[0] and total['strong_gadget_components'] >= floor[1]}


def receipt(lock, archive_sha, scope, within, quarantine, tables, items, source_counts):
    measuring = {'fit': COMMISSION} if scope == 'commissioning' else FLOORS
    measures = {k: count_role(within[k], tables, items, v) for k, v in measuring.items()}
    return {'study': STUDY, 'scope': scope, 'archive_sha256': archive_sha,
            'stage_manifest_sha256': sha(Path(__file__).with_name('E672_STAGE.sha256').read_bytes()),
            'source_lock_sha256': LOCK_SHA256, 'protocol_sha256': lock['protocol_sha256'],
            'eligible_metrics': measures, 'passed': all(x['passed'] for x in measures.values()),
            'upstream_bank_report_component_ceiling': lock['upstream_bank_report_component_ceiling'],
            'commissioning_preassigned_fit_only': scope == 'commissioning',
            'assessment_annotation_semantics_opened': scope == 'project-capacity',
            'bank_tables_opened': False, 'publisher_subset_files_opened': False,
            'ranker_or_encoder_executed': False, 'individual_rows_emitted': False,
            'exact_project_lineage_scope': 'GENESIS-five-digit-and-exact-normalized-bank-and-question',
            'cross_study_raw_equality_verified': False,
            'quarantined_cross_role_components': len(quarantine),
            'quarantined_tables': sum(map(len, quarantine)),
            'remaining_roles': {role: {'components': len(groups), 'tables': sum(map(len, groups))}
                                for role, groups in within.items()}, **source_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--archive-sha256', required=True)
    parser.add_argument('--stage-sha256', required=True)
    parser.add_argument('--scope', choices=('commissioning', 'project-capacity'), required=True)
    parser.add_argument('--commissioning-receipt', type=Path)
    parser.add_argument('--commissioning-sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    directory = Path(__file__).absolute().parent
    os.umask(0o077)
    try:
        check_stage(directory, args.stage_sha256)
        lock = exact_object(directory.joinpath('SOURCE_LOCK_E672.json').read_bytes(), LOCK_SHA256)
        require(sha(directory.joinpath('PROSPECTIVE_E672.md').read_bytes()) == lock['protocol_sha256'],
                'prospective-protocol-digest')
        previous = None
        if args.scope == 'project-capacity':
            require(args.commissioning_receipt is not None, 'commissioning-receipt-required')
            previous = exact_object(args.commissioning_receipt.read_bytes(), args.commissioning_sha256)
            require(previous['scope'] == 'commissioning' and previous['passed'] is True
                    and previous['archive_sha256'] == args.archive_sha256, 'commissioning-authorization')
        else:
            require(args.commissioning_receipt is None and args.commissioning_sha256 is None,
                    'unrequested-parent-receipt')
        require(not args.output.exists(), 'output-exists')
        with args.archive.open('rb') as f:
            mode = os.fstat(f.fileno()).st_mode
            require(stat.S_ISREG(mode) and not (mode & 0o077), 'owner-only-archive')
            body = f.read(lock['archive_max_bytes'] + 1)
        require(len(body) <= lock['archive_max_bytes'], 'zip-byte-cap')
        require(sha(body) == args.archive_sha256, 'archive-digest')
        government, bank = lineage(lock)
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            tables, items, source_counts = read_source(Archive(z, lock), government, bank)
        within, quarantine = graph(tables, items, government, FIT_COUNTS)
        parts = (within, quarantine, tables, items, source_counts)
        if previous is not None:
            require(receipt(lock, args.archive_sha256, 'commissioning', *parts) == previous,
                    'exact-commissioning-replay')
        result = receipt(lock, args.archive_sha256, args.scope, *parts)
        if previous is not None:
            result['commissioning_receipt_sha256'] = args.commissioning_sha256
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as f:
            f.write(encoded(result))
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, args.output)
    except (Stop, OSError, KeyError, ValueError, csv.Error, zipfile.BadZipFile) as error:
        raise SystemExit('e672-' + (str(error) if isinstance(error, Stop) else 'exact-source-stop')) from None


if __name__ == '__main__':
    main()
