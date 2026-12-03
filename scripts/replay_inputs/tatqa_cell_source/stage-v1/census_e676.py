#!/usr/bin/env python3
"""Exact, count-only commissioning for the author TAT-QA development release."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import unicodedata

HERE = Path(__file__).resolve().parent
STUDY = 'kam-e676-tatqa-development-cell-source-v1'
LOCK_SHA256 = '9522c220e39c254e17574f9b0833ff8813800c0bc73bf5736e559642ea30d8f3'
MISSING = {'', '-', '–', '—', '...', 'n/a', 'na', 'unnamed'}
UNSIGNED_NUMBER = r'\$?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?%?'
DECIMAL = re.compile(rf'(?:[-−+]?{UNSIGNED_NUMBER}|\({UNSIGNED_NUMBER}\))\Z')


class Stop(Exception):
    pass


def require(condition, code):
    if not condition:
        raise Stop(code)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def exact_json(raw):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate-json-key')
            result[key] = value
        return result

    def reject_constants(value):
        raise Stop('nonfinite-json-number')

    return json.loads(raw.decode('utf-8'), object_pairs_hook=object_pairs, parse_constant=reject_constants)


def authenticate_stage(expected):
    manifest = (HERE / 'E676_STAGE.sha256').read_bytes()
    require(digest(manifest) == expected, 'stage-sha256')
    seen = set()
    for row in manifest.decode('ascii').splitlines():
        match = re.fullmatch(r'([a-f0-9]{64})  ([A-Za-z0-9_.-]+)', row)
        require(match is not None, 'manifest-entry')
        expected_sha, name = match.groups()
        require(name not in seen and digest((HERE / name).read_bytes()) == expected_sha, 'stage-artifact')
        seen.add(name)
    require({'census_e676.py', 'SOURCE_LOCK_E676.json', 'PROSPECTIVE_E676.md'} <= seen, 'stage-members')
    return digest(manifest)


def source_lock():
    raw = (HERE / 'SOURCE_LOCK_E676.json').read_bytes()
    require(digest(raw) == LOCK_SHA256, 'source-lock')
    lock = exact_json(raw)
    require(lock['study'] == STUDY and digest((HERE/'PROSPECTIVE_E676.md').read_bytes())
            == lock['stage_protocol_sha256'], 'prospective-stage')
    return lock


def verify_tree(lock, raw):
    require(digest(raw) == lock['git_tree_listing_sha256'] and len(raw) == lock['git_tree_listing_bytes'],
            'tree-listing-pin')
    tree = exact_json(raw)
    require(tree['truncated'] is False and tree['sha'] in {lock['commit'], lock['root_git_tree_sha1']},
            'tree-listing-scope')
    entries, directories = {}, defaultdict(list)
    for entry in tree['tree']:
        path = entry['path']
        require(path not in entries and entry['type'] in {'blob', 'tree'}, 'tree-node-type')
        directory, _, name = path.rpartition('/')
        directories[directory].append((name, entry))
        entries[path] = entry
    require(set(directories) - {''} == {path for path, value in entries.items() if value['type'] == 'tree'},
            'tree-directory-closure')
    for dir_name, children in directories.items():
        children.sort(key=lambda x: x[0].encode() + (b'/' if x[1]['type'] == 'tree' else b''))
        payload = b''.join(f"{int(value['mode'], 8):o} {name}".encode() + b'\0' + bytes.fromhex(value['sha'])
                           for name, value in children)
        tree_sha = hashlib.sha1(f'tree {len(payload)}\0'.encode() + payload).hexdigest()
        require(tree_sha == (entries[dir_name]['sha'] if dir_name else lock['root_git_tree_sha1']), 'exact-git-tree')
    for publication in ('development_object', 'reader_object'):
        pin = lock[publication]
        entry = entries[pin['path']]
        require((entry['type'], entry['sha'], entry['size']) == ('blob', pin['git_blob_sha1'], pin['bytes']),
                'publisher-blob-pin')
    return len(entries), len(directories)


def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def numeric(value):
    return bool(DECIMAL.fullmatch(value))


def occurs(literal, q):
    return bool(re.search(r'(?<!\w)' + re.escape(literal) + r'(?!\w)', q))


def distinctly_labeled(keys):
    return not (set(keys) & MISSING) and len(set(keys)) == len(keys)


def parse_containers(data, expected_contexts, expected_qas):
    require(isinstance(data, list) and len(data) == expected_contexts, 'edition-context-count')
    parsed = []
    for doc in data:
        require(isinstance(doc, dict) and isinstance(doc.get('table'), dict), 'table-context-schema')
        source = doc['table']
        matrix = source.get('table')
        require(isinstance(source.get('uid'), str) and source['uid'] and isinstance(matrix, list)
                and all(isinstance(row, list) and all(isinstance(value, str) for value in row) for row in matrix),
                'publisher-table-carrier')
        paragraphs = doc.get('paragraphs')
        questions = doc.get('questions')
        require(isinstance(paragraphs, list) and all(isinstance(p, dict) and isinstance(p.get('text'), str)
                                                   for p in paragraphs), 'publisher-paragraph-carrier')
        require(isinstance(questions, list) and all(isinstance(q, dict) and isinstance(q.get('uid'), str)
                                                  and isinstance(q.get('question'), str) and q['uid']
                                                  and normalize(q['question']) for q in questions), 'publisher-question-carrier')
        parsed.append((source['uid'], matrix, paragraphs, questions))
    require(sum(len(x[3]) for x in parsed) == expected_qas, 'edition-question-count')
    return parsed


def components(documents):
    parent = list(range(len(documents)))
    seen = {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, (uid, matrix, paragraphs, questions) in enumerate(documents):
        identity = [('table-uid', uid), ('ordered-table', tuple(tuple(map(normalize, row)) for row in matrix))]
        identity += [('question-uid', q['uid']) for q in questions]
        identity += [('question-text', normalize(q['question'])) for q in questions]
        identity += [('paragraph-text', normalize(p['text'])) for p in paragraphs if normalize(p['text'])]
        identity += [('paragraph-uid', p['uid']) for p in paragraphs if isinstance(p.get('uid'), str) and p['uid']]
        for key in identity:
            a, b = sorted((find(i), find(seen.setdefault(key, i))))
            parent[b] = a
    out = defaultdict(list)
    for i in range(len(documents)):
        out[find(i)].append(i)
    return list(out.values())


def annotation(question):
    if question.get('answer_from') != 'table' or question.get('answer_type') != 'span':
        return 'not_table_only_span', None
    if (question.get('req_comparison') is not False or question.get('scale') not in ('', None)
            or question.get('derivation') not in ('', None) or question.get('rel_paragraphs') not in ([], None)):
        return 'extra_reasoning_or_evidence', None
    mapping = question.get('mapping')
    if (not isinstance(mapping, dict) or set(mapping) - {'table', 'paragraph'} or mapping.get('paragraph')
            or not isinstance(mapping.get('table'), list) or len(mapping['table']) != 1):
        return 'no_unambiguous_authored_cell', None
    indexed = mapping['table'][0]
    if (not isinstance(indexed, list) or len(indexed) != 2 or not
            all(type(coord) is int and coord >= 0 for coord in indexed)):
        return 'no_unambiguous_authored_cell', None
    answer = question.get('answer')
    if isinstance(answer, list) and len(answer) == 1:
        answer = answer[0]
    if not isinstance(answer, str) or not normalize(answer):
        return 'no_single_literal_answer', None
    return 'direct_coordinate_candidates', (indexed[0], indexed[1], normalize(answer))


def diagnose_table(table, questions):
    counts = Counter(questions=len(questions))
    if len(table) < 3 or len(table[0]) < 3 or any(len(row) != len(table[0]) for row in table):
        counts['unsupported_bank_shape'] = 1
        return counts
    rows = [tuple(map(normalize, row)) for row in table]
    if not distinctly_labeled(rows[0][1:]) or not distinctly_labeled([row[0] for row in rows[1:]]):
        counts['ambiguous_header_layout'] = 1
        return counts
    counts['clear_rectangular_axis_layout'] = 1
    values = Counter(cell for row in rows[1:] for cell in row[1:])
    by_question = defaultdict(list)
    for question in questions:
        by_question[normalize(question['question'])].append(annotation(question))
    counts['collapsed_duplicate_question_rows'] = len(questions) - len(by_question)
    winners = []
    for q, variants in by_question.items():
        if len(set(variants)) != 1:
            counts['conflicting_normalized_question_labels'] += 1
            continue
        status, target = variants[0]
        counts[status] += 1
        if target is None:
            continue
        r, c, literal = target
        if r == 0 or c == 0 or r >= len(rows) or c >= len(rows[0]) or rows[r][c] != literal:
            counts['coordinate_or_literal_stop'] += 1
            continue
        if literal in MISSING or values[literal] != 1 or occurs(literal, q):
            counts['duplicate_blank_or_echo_target'] += 1
            continue
        family = numeric(literal)

        def admissible(value):
            return value not in MISSING and value != literal and numeric(value) == family

        same_row = any(admissible(value) for j, value in enumerate(rows[r]) if j not in {0, c})
        same_column = any(admissible(row[c]) for i, row in enumerate(rows) if i not in {0, r})
        counts['missing_row_rival'] += not same_row
        counts['missing_column_rival'] += not same_column
        if not (same_row and same_column):
            continue
        counts['both_axis_endpoints'] += 1
        counts['both_header_literals_in_question'] += occurs(rows[r][0], q) and occurs(rows[0][c], q)
        winners.append((q, r, c, literal, family))
    for (q1, r1, c1, x, a), (q2, r2, c2, y, b) in combinations(winners, 2):
        if r1 == r2 or c1 == c2 or a != b or occurs(x, q2) or occurs(y, q1):
            continue
        four = {x, y, rows[r1][c2], rows[r2][c1]}
        if len(four) == 4 and not (four & MISSING) and all(numeric(cell) == a for cell in four):
            counts['strong_diagonal_pairs'] += 1
    return counts


COUNT_FIELDS = ('questions', 'unsupported_bank_shape', 'ambiguous_header_layout', 'clear_rectangular_axis_layout',
                'collapsed_duplicate_question_rows', 'conflicting_normalized_question_labels', 'not_table_only_span',
                'extra_reasoning_or_evidence', 'no_unambiguous_authored_cell', 'no_single_literal_answer',
                'direct_coordinate_candidates', 'coordinate_or_literal_stop', 'duplicate_blank_or_echo_target',
                'missing_row_rival', 'missing_column_rival', 'both_axis_endpoints',
                'both_header_literals_in_question', 'strong_diagonal_pairs')


def census(data, lock):
    docs = parse_containers(data, lock['author_contexts'], lock['author_questions'])
    groups = components(docs)
    rows = [diagnose_table(table, questions) for _, table, _, questions in docs]
    totals = Counter()
    for row in rows:
        totals.update(row)
    axes = sum(any(rows[i]['both_axis_endpoints'] for i in comp) for comp in groups)
    strong = sum(any(rows[i]['strong_diagonal_pairs'] for i in comp) for comp in groups)
    return {**{key: totals[key] for key in COUNT_FIELDS}, 'contexts': len(docs),
            'observable_components': len(groups), 'largest_component_contexts': max(map(len, groups), default=0),
            'both_axis_tables': sum(bool(row['both_axis_endpoints']) for row in rows),
            'strong_diagonal_tables': sum(bool(row['strong_diagonal_pairs']) for row in rows),
            'both_axis_observable_components': axes, 'strong_diagonal_observable_components': strong,
            'both_axis_component_floor': lock['floor_both_axis_components'],
            'strong_diagonal_component_floor': lock['floor_gadget_components'],
            'passed': axes >= lock['floor_both_axis_components'] and strong >= lock['floor_gadget_components']}


def read_development(path, supplied_sha, lock):
    pin = lock['development_object']
    with path.open('rb') as stream:
        mode = os.fstat(stream.fileno()).st_mode
        require(stat.S_ISREG(mode) and mode & 0o077 == 0, 'private-regular-development-file')
        source = stream.read(pin['bytes'] + 1)
    require(len(source) == pin['bytes'] and digest(source) == supplied_sha
            and git_blob(source) == pin['git_blob_sha1'], 'exact-author-development-object')
    return exact_json(source)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage-sha256', required=True)
    cli.add_argument('--development', type=Path, required=True)
    cli.add_argument('--development-sha256', required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        stage = authenticate_stage(args.stage_sha256)
        lock = source_lock()
        verify_tree(lock, (HERE / 'TATQA_GIT_TREE.metadata.json').read_bytes())
        require(not args.output.exists() and args.output.parent.is_dir(), 'output-path')
        data = read_development(args.development, args.development_sha256, lock)
        result = census(data, lock)
        receipt = {'study': STUDY, 'scope': 'official-development-source-only', 'stage_sha256': stage,
                   'source_lock_sha256': LOCK_SHA256, 'author_development_sha256': args.development_sha256,
                   'author_development_git_blob_sha1': lock['development_object']['git_blob_sha1'],
                   'publisher_train_or_test_opened': False, 'individual_records_emitted': False,
                   'scorer_executed': False, 'report_and_cross_benchmark_disjointness_verified': False, **result}
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as stream:
            stream.write(canonical(receipt))
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, args.output)
    except (Stop, OSError, ValueError, TypeError, KeyError) as exc:
        raise SystemExit('e676-' + (str(exc) if isinstance(exc, Stop) else 'source-runtime-stop')) from None


if __name__ == '__main__':
    main()
