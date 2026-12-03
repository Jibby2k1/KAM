#!/usr/bin/env python3
"""E672 owner-only replay through the exact author's OpenCSV release."""

import argparse
import csv
import io
import os
from pathlib import Path
import stat
import struct
import subprocess
import tempfile
import zipfile

import census_e672 as prior

HERE = Path(__file__).resolve().parent
LOCK_PIN = '886475fb5e334e4c1e1e239e1eecb77cbac6d9503e67414255ddc78e197d73b3'
STUDY = 'kam-e672-german-table-author-parser-v2'
MAX_REPLY = 4 * 1024 * 1024
INPUT = 0x45363732
OUTPUT = 0x4D363732


def words(*integers):
    return struct.pack('>' + len(integers) * 'I', *integers)


def compatibility_lock():
    lock = prior.exact_object((HERE / 'COMPATIBILITY_LOCK_E672_V2.json').read_bytes(), LOCK_PIN)
    prior.require(lock['study'] == STUDY and
                  prior.sha((HERE / 'COMPATIBILITY_E672_V2.md').read_bytes()) == lock['compatibility_protocol_sha256'],
                  'v2-compatibility-protocol')
    pom = (HERE / 'upstream/pom.xml').read_bytes()
    prior.require(prior.sha(pom) == lock['author_pom_sha256']
                  and prior.blob_sha(pom) == lock['author_pom_git_blob_sha1'], 'v2-publisher-pom')
    return lock


def codec_in(raw_files):
    prior.require(0 < len(raw_files) <= 236, 'v2-parser-input-count')
    for raw in raw_files:
        prior.require(0 < len(raw) <= 4096, 'v2-parser-input-size')
        prior.require('\0' not in raw.decode('utf-8', errors='strict'), 'v2-null-table-content')
    return words(INPUT, len(raw_files)) + b''.join(words(len(raw)) + raw for raw in raw_files)


def codec_out(raw, file_count):
    prior.require(len(raw) <= MAX_REPLY, 'v2-parser-reply-size')
    view = io.BytesIO(raw)

    def word():
        field = view.read(4)
        prior.require(len(field) == 4, 'v2-parser-reply-truncated')
        return struct.unpack('>I', field)[0]

    prior.require(word() == OUTPUT and word() == file_count, 'v2-parser-reply-envelope')
    results = []
    for _ in range(file_count):
        nrows = word()
        prior.require(nrows <= 4096, 'v2-parser-reply-rows')
        rows = []
        for _ in range(nrows):
            width = word()
            prior.require(width <= 4096, 'v2-parser-reply-width')
            row = []
            for _ in range(width):
                length = word()
                prior.require(length <= 4096, 'v2-parser-reply-cell-size')
                data = view.read(length)
                prior.require(len(data) == length, 'v2-parser-reply-truncated-cell')
                row.append(data.decode('utf-8', errors='strict'))
            rows.append(row)
        results.append(rows)
    prior.require(view.read(1) == b'', 'v2-parser-reply-trailing')
    return results


class AuthorParser:
    def __init__(self, java, artifact_directory, lock):
        prior.require(java.is_absolute() and java.is_file() and os.access(java, os.X_OK), 'v2-java-executable')
        classpath = []
        for name, meta in lock['runtime_jars'].items():
            path = artifact_directory / name
            with path.open('rb') as f:
                raw = f.read(meta['bytes'] + 1)
            prior.require(len(raw) == meta['bytes'] and prior.sha(raw) == meta['sha256'], 'v2-maven-jar')
            classpath.append(str(path.absolute()))
        prior.require(all(os.pathsep not in path for path in classpath), 'v2-classpath')
        self.java_pin = prior.sha(java.read_bytes())
        self.argv = [str(java), '-Dfile.encoding=UTF-8', '-Xmx128m', '--class-path',
                     os.pathsep.join(classpath), str(HERE / 'E672PublisherCSV.java')]

    def parse(self, files):
        wire = codec_in(files)
        try:
            answer = subprocess.run(self.argv, input=wire, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    cwd=HERE, timeout=60, check=False, env={'LC_ALL': 'C', 'LANG': 'C'})
        except (OSError, subprocess.TimeoutExpired):
            raise prior.Stop('v2-publisher-parser-launch') from None
        prior.require(answer.returncode == 0, 'v2-publisher-parser-stop')
        return codec_out(answer.stdout, len(files))


def physical_fixture(author):
    valid = b'Stadt;"Nord;Teil";"Sued ""Ost"""\r\nA;1;\r\n'
    strict_reject = b'"a"x;b\n'
    differing_valid = b'a\\b;c\n'
    multiline = b'a;"b\nc"\nx;y\n'
    files = [valid, strict_reject, differing_valid, multiline]
    expected = [[['Stadt', 'Nord;Teil', 'Sued "Ost"'], ['A', '1', '']],
                [['ax', 'b']], [['ab', 'c']], [['a', 'b\nc'], ['x', 'y']]]
    prior.require(author.parse(files) == expected and
                  list(reversed(author.parse(list(reversed(files))))) == expected, 'v2-physical-generated-canary')
    try:
        author.parse([b'a;"unterminated\n'])
    except prior.Stop as exc:
        prior.require(str(exc) == 'v2-publisher-parser-stop', 'v2-physical-pending-fixture-stop')
    else:
        raise prior.Stop('v2-physical-pending-fixture-accepted')
    return {'status': 'generated-publisher-parser-exact', 'fixtures': 5,
            'forward_reverse_exact': True, 'pending_quote_stopped': True,
            'java_executable_sha256': author.java_pin}


def canonical_bytes(matrix):
    buf = io.StringIO(newline='')
    writer = csv.writer(buf, delimiter=';', lineterminator='\r\n')
    writer.writerows(matrix)
    return buf.getvalue().encode('utf-8')


def compare_tables(raw_by_name, author):
    names = sorted(raw_by_name)
    files = [raw_by_name[name] for name in names]
    resolved = author.parse(files)
    replay = author.parse(list(reversed(files)))
    prior.require(resolved == list(reversed(replay)) and len(resolved) == len(names), 'v2-publisher-exact-replay')
    authoritative = {}
    alternate = {}
    counts = {'total': len(names), 'strict_valid': 0, 'strict_quote_rejected': 0,
              'strict_valid_equal': 0, 'strict_valid_disagreement': 0,
              'strict_invalid_authoritative': 0, 'canonical_roundtrip_exact': 0}
    for name, original, matrix in zip(names, files, resolved, strict=True):
        emitted = canonical_bytes(matrix)
        prior.require(prior.csv_rows(emitted, ';') == matrix, 'v2-publisher-roundtrip')
        authoritative[name] = emitted
        counts['canonical_roundtrip_exact'] += 1
        try:
            strict_matrix = prior.csv_rows(original, ';')
        except csv.Error as exc:
            prior.require(str(exc) == "';' expected after '\"'", 'v2-unexpected-strict-csv-error')
            counts['strict_quote_rejected'] += 1
            counts['strict_invalid_authoritative'] += 1
            continue
        counts['strict_valid'] += 1
        if strict_matrix == matrix:
            counts['strict_valid_equal'] += 1
        else:
            counts['strict_valid_disagreement'] += 1
            alternate[name] = strict_matrix
    return authoritative, alternate, counts


class MatrixArchive:
    def __init__(self, archive, authoritative):
        self.archive = archive
        self.objects = archive.objects
        self.reads = archive.reads
        self.tables = {prior.PREFIX + name: value for name, value in authoritative.items()}

    def read(self, path):
        if path in self.tables:
            prior.require(path in self.reads, 'v2-table-original-pin-before-parsed-use')
            return self.tables[path]
        return self.archive.read(path)


def graph_with_concordance(tables, items, government, alternate, fit_counts):
    # Alternate parser matrices enter the unchanged graph as same-family aliases.
    # Remove those virtual entries before any physical table counts or score eligibility.
    shadow = {f'@alt:{name}': name for name in alternate}
    merged_tables = dict(tables, **{alias: alternate[name] for alias, name in shadow.items()})
    merged_government = dict(government, **{alias: government[name] for alias, name in shadow.items()})
    grouped, crossing = prior.graph(merged_tables, items, merged_government, fit_counts)
    clear = {role: [] for role in prior.ROLES}
    quarantined = []
    counts = {'ambiguous_parser_components': 0, 'ambiguous_parser_component_tables': 0,
              'cross_role_components_before_parser_quarantine': len(crossing)}
    for role, groups in [*grouped.items(), ('quarantine', crossing)]:
        for group in groups:
            known = [name for name in group if name not in shadow]
            different = len(known) < len(group)
            if different:
                counts['ambiguous_parser_components'] += 1
                counts['ambiguous_parser_component_tables'] += len(known)
            (quarantined if different or role == 'quarantine' else clear[role]).append(known)
    return clear, quarantined, counts


def write_safe(path, card):
    prior.require(not path.exists(), 'v2-output-exists')
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(prior.encoded(card))
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage-sha256', required=True)
    cli.add_argument('--java', type=Path, required=True)
    cli.add_argument('--jars', type=Path, required=True)
    cli.add_argument('--scope', choices=('physical-fixture', 'concordance-only', 'commissioning', 'project-capacity'),
                     required=True)
    cli.add_argument('--archive', type=Path)
    cli.add_argument('--concordance-receipt', type=Path)
    cli.add_argument('--concordance-sha256')
    cli.add_argument('--commissioning-receipt', type=Path)
    cli.add_argument('--commissioning-sha256')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        prior.check_stage(HERE, args.stage_sha256)
        compat = compatibility_lock()
        parser_parent = None
        if args.scope in {'commissioning', 'project-capacity'}:
            prior.require(args.concordance_receipt is not None, 'v2-concordance-parent-required')
            parser_parent = prior.exact_object(args.concordance_receipt.read_bytes(), args.concordance_sha256)
            prior.require(parser_parent['scope'] == 'concordance-only' and parser_parent['study'] == STUDY
                          and parser_parent['archive_sha256'] == compat['archive_sha256']
                          and parser_parent['stage_manifest_sha256'] == args.stage_sha256
                          and parser_parent['annotations_opened'] is False, 'v2-concordance-parent-authorization')
        else:
            prior.require(args.concordance_receipt is None and args.concordance_sha256 is None,
                          'v2-unrequested-concordance-parent')
        previous = None
        if args.scope == 'project-capacity':
            prior.require(args.commissioning_receipt is not None, 'v2-commissioning-parent-required')
            previous = prior.exact_object(args.commissioning_receipt.read_bytes(), args.commissioning_sha256)
            prior.require(previous['study'] == STUDY and previous['scope'] == 'commissioning'
                          and previous['passed'] is True and previous['archive_sha256'] == compat['archive_sha256']
                          and previous['stage_manifest_sha256'] == args.stage_sha256,
                          'v2-commissioning-parent-authorization')
        else:
            prior.require(args.commissioning_receipt is None and args.commissioning_sha256 is None,
                          'v2-unrequested-parent')
        prior.require(not args.output.exists() and args.output.parent.is_dir(), 'v2-output-path')
        prior.require((args.archive is None) == (args.scope == 'physical-fixture'), 'v2-role-input-scope')
        author = AuthorParser(args.java, args.jars, compat)
        canary = physical_fixture(author)
        overlay = {'study': STUDY, 'compatibility_lock_sha256': LOCK_PIN,
                   'compatibility_protocol_sha256': compat['compatibility_protocol_sha256'],
                   'v1_stage_sha256': compat['parent_stage_sha256'], 'v1_stop': compat['parent_stop'],
                   'stage_manifest_sha256': args.stage_sha256, 'publisher_parser_canary': canary}
        if args.scope == 'physical-fixture':
            write_safe(args.output, {**overlay, 'scope': args.scope, 'original_source_opened': False})
            return
        lock = prior.exact_object((HERE / 'SOURCE_LOCK_E672.json').read_bytes(), prior.LOCK_SHA256)
        prior.require(prior.sha((HERE / 'PROSPECTIVE_E672.md').read_bytes()) == lock['protocol_sha256']
                      == compat['parent_protocol_sha256'], 'v2-v1-protocol-pin')
        with args.archive.open('rb') as f:
            mode = os.fstat(f.fileno()).st_mode
            prior.require(stat.S_ISREG(mode) and not (mode & 0o077), 'v2-owner-only-archive')
            body = f.read(compat['archive_bytes'] + 1)
        prior.require(len(body) == compat['archive_bytes'] and prior.sha(body) == compat['archive_sha256'],
                      'v2-exact-captured-archive')
        government, bank = prior.lineage(lock)
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            archive = prior.Archive(z, lock)
            raw = {name: archive.read(prior.PREFIX + name) for name in sorted(government)}
            authoritative, alternate, counts = compare_tables(raw, author)
            prior.require(counts['strict_valid'] == compat['strict_valid_expected'] and
                          counts['strict_quote_rejected'] == compat['strict_quote_rejected_expected'],
                          'v2-strict-original-diagnostic-replay')
            parser_receipt = {**overlay, 'scope': 'concordance-only', 'archive_sha256': compat['archive_sha256'],
                              'publisher_table_parser_counts': counts, 'annotations_opened': False,
                              'bank_tables_opened': False, 'publisher_subset_files_opened': False,
                              'individual_rows_emitted': False}
            if args.scope == 'concordance-only':
                write_safe(args.output, parser_receipt)
                return
            prior.require(parser_parent == parser_receipt, 'v2-exact-concordance-replay')
            try:
                tables, items, source_counts = prior.read_source(MatrixArchive(archive, authoritative), government, bank)
            except (csv.Error, UnicodeError):
                raise prior.Stop('v2-original-annotation-parser-stop') from None
        within, quarantine, concordance = graph_with_concordance(tables, items, government, alternate, prior.FIT_COUNTS)
        parts = (within, quarantine, tables, items, source_counts)
        overlay = {**overlay, 'publisher_table_parser_counts': counts,
                   'concordance_receipt_sha256': args.concordance_sha256, **concordance}
        if previous is not None:
            earlier = prior.receipt(lock, compat['archive_sha256'], 'commissioning', *parts)
            prior.require({**earlier, **overlay} == previous, 'v2-exact-commissioning-replay')
        final = prior.receipt(lock, compat['archive_sha256'], args.scope, *parts)
        if previous is not None:
            final['commissioning_receipt_sha256'] = args.commissioning_sha256
        write_safe(args.output, {**final, **overlay})
    except (prior.Stop, OSError, ValueError, TypeError, KeyError, csv.Error, zipfile.BadZipFile) as exc:
        raise SystemExit('e672-' + (str(exc) if isinstance(exc, prior.Stop) else 'v2-source-runtime-stop')) from None


if __name__ == '__main__':
    main()
