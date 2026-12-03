"""Offline count-only qualification for the pinned ConditionalQA development role."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import html
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import unicodedata
from urllib.parse import urlsplit


STUDY = 'kam-conditionalqa-development-source-e566-v1'
ROOT = Path(__file__).resolve().parent
COMMIT = '77bd295952daf415548b3244db10880d3d55cfe0'
PINS = {
    'development_questions': (299726, '18897c1134859a6deb23a7368da26d21d6e8d96e'),
    'shared_document_carrier': (6286258, '200464ae6568ee6bf6ce3324485be07d6d678b8a'),
}
NATIVE_SCOPE = (285, 59, 652)
STRICT_MIN, STRONG_MIN = 24, 8
PAIR_SALT = b'kam-e566-fixed-strong-first\x00'
TAG = re.compile(r'<(h[1-4]|p|li|tr)>(.*?)</\1>', re.S)
NESTED_BANK_TAG = re.compile(r'</?(?:h[1-4]|p|li|tr)(?:\s[^<>]*)?>', re.I)
WORD = re.compile(r'[^\W_]+', re.UNICODE)
SPACE = re.compile(rb'[\x20\t\n\r]*')
STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"')
ATOM = re.compile(rb'(?:null|false|true|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)')


class SourceStop(ValueError):
    pass


def guard(test, code):
    if not test:
        raise SourceStop(code)


def json_bytes(x):
    return (json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def blob_id(raw):
    head = f'blob {len(raw)}\0'.encode('ascii')
    return hashlib.sha1(head + raw).hexdigest()


def unique_fields(items):
    merged = {}
    for field, value in items:
        guard(field not in merged, 'duplicate_json_field')
        merged[field] = value
    return merged


def forbidden_constant(_):
    raise SourceStop('nonstandard_json_constant')


def decode(raw):
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=unique_fields, parse_constant=forbidden_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise SourceStop('invalid_source_json') from None


def sealed_bytes(path, pin):
    guard(path.is_absolute() and path == path.resolve(strict=True), 'absolute_canonical_owner_input')
    size, git_sha1 = pin
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as owner_file:
        fs = os.fstat(owner_file.fileno())
        guard(stat.S_ISREG(fs.st_mode) and fs.st_uid == os.getuid() and not fs.st_mode & 0o077,
              'owner_only_regular_input')
        guard(fs.st_size == size, 'exact_publisher_object_byte_size')
        raw = owner_file.read(size + 1)
    guard(len(raw) == size and blob_id(raw) == git_sha1, 'exact_publisher_git_blob')
    return raw


class Catalog:
    """Walk JSON byte ranges and materialize only exact development records."""

    def __init__(self, raw):
        self.raw = raw

    def space(self, i):
        return SPACE.match(self.raw, i).end()

    def string_end(self, i):
        m = STRING.match(self.raw, i)
        guard(m is not None, 'carrier_malformed_json_string')
        return m.end()

    def end(self, i, depth=0):
        guard(depth <= 32, 'carrier_nesting_bound')
        i = self.space(i)
        first = self.raw[i:i+1]
        if first == b'"':
            return self.string_end(i)
        if first in (b'{', b'['):
            return self.members(i, depth + 1)
        atom = ATOM.match(self.raw, i)
        guard(atom is not None, 'carrier_malformed_json_value')
        return atom.end()

    def members(self, i, depth=0, receive=None):
        first = self.raw[i:i+1]
        guard(first in (b'{', b'['), 'carrier_expected_object_or_array')
        stop = b'}' if first == b'{' else b']'
        i = self.space(i+1)
        if self.raw[i:i+1] == stop:
            return i + 1
        while True:
            field = None
            if first == b'{':
                field = (i, self.string_end(i))
                colon = self.space(field[1])
                guard(self.raw[colon:colon+1] == b':', 'carrier_missing_object_colon')
                i = self.space(colon + 1)
            end = self.end(i, depth)
            if receive is not None:
                receive(field, (i, end))
            i = self.space(end)
            term = self.raw[i:i+1]
            if term == stop:
                return i + 1
            guard(term == b',', 'carrier_missing_member_separator')
            i = self.space(i + 1)

    def read(self, span):
        return decode(self.raw[span[0]:span[1]])

    def index(self, wanted, max_documents, consume_document=None):
        rows = {}
        seen = set()
        start = self.space(0)
        root_shape = self.raw[start:start+1]
        guard(root_shape in (b'{', b'['), 'carrier_expected_collection')

        def visit(field, span):
            guard(self.raw[span[0]:span[0]+1] == b'{', 'carrier_expected_document_object')
            if field is not None:
                url = self.read(field)
            else:
                captured = []

                def identify(field_range, value_range):
                    if self.read(field_range) == 'url':
                        guard(not captured, 'carrier_duplicate_document_url_field')
                        captured.append(self.read(value_range))

                self.members(span[0], receive=identify)
                guard(len(captured) == 1, 'carrier_missing_document_url')
                url = captured[0]
            guard(isinstance(url, str) and bool(url), 'carrier_non_string_document_url')
            guard(url not in seen, 'carrier_duplicate_document_url')
            seen.add(url)
            guard(len(seen) <= max_documents, 'carrier_document_count_bound')
            if url in wanted:
                payload = self.read(span)
                guard(payload.get('url', url) == url, 'carrier_url_field_index_mismatch')
                rows[url] = payload
                if consume_document is not None:
                    consume_document(url)

        end = self.members(start, receive=visit)
        guard(self.space(end) == len(self.raw), 'carrier_trailing_bytes')
        guard(rows.keys() == wanted, 'exact_raw_url_join_for_all_dev_documents')
        return rows, len(seen), 'url_keyed_object' if root_shape == b'{' else 'list_of_url_records'


def normalize(value):
    return tuple(WORD.findall(unicodedata.normalize('NFKC', value).casefold()))


def shingles(words):
    return {words[i:i+5] for i in range(max(0, len(words) - 4))}


def near_scenario(a, b):
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    if len(short) < 8:
        return False
    if any(long[i:i+len(short)] == short for i in range(len(long) - len(short) + 1)):
        return True
    ls, rs = shingles(short), shingles(long)
    return 5 * len(ls & rs) >= 4 * min(len(ls), len(rs))


def route_handle(raw):
    if any(ord(c) < 32 for c in raw):
        return None
    try:
        p = urlsplit(raw)
    except ValueError:
        return None
    if p.scheme not in ('http', 'https') or p.netloc.casefold() not in ('gov.uk', 'www.gov.uk'):
        return None
    route = tuple(part.casefold() for part in p.path.split('/') if part)
    if not route or any(not re.fullmatch(r'[a-z0-9][a-z0-9._-]*', s) for s in route):
        return None
    family_length = {'government': 3, 'guidance': 2}.get(route[0], 1)
    family = route[:family_length]
    return route, family


@dataclass(frozen=True)
class Document:
    kinds: tuple
    normalized: tuple
    section_ids: tuple
    locations: dict
    prose: frozenset
    route: tuple
    family: tuple
    shingles: frozenset


@dataclass(frozen=True)
class Endpoint:
    identifier: object
    url: str
    question: tuple
    scenario: tuple
    support: frozenset


def full_document(url, source):
    route = route_handle(url)
    if route is None:
        return None, 'unsupported_original_govuk_route'
    elements = source.get('contents')
    if not isinstance(elements, list) or not elements:
        return None, 'missing_or_empty_complete_contents'
    kinds, normalized, section_ids = [], [], []
    locations = defaultdict(list)
    prose = set()
    section = -1
    for i, element in enumerate(elements):
        if not isinstance(element, str):
            return None, 'malformed_original_tagged_element'
        parsed = TAG.fullmatch(element.strip())
        if parsed is None or NESTED_BANK_TAG.search(parsed.group(2)):
            return None, 'malformed_original_tagged_element'
        kind, content = parsed.groups()
        words = normalize(html.unescape(content))
        if kind.startswith('h'):
            if words:
                section = i
        elif words:
            prose.add(i)
        locations[element].append(i)
        kinds.append(kind)
        normalized.append((kind, words))
        section_ids.append(section)
    all_words = tuple(w for _, words in normalized for w in words)
    return Document(tuple(kinds), tuple(normalized), tuple(section_ids), dict(locations), frozenset(prose),
                    route[0], route[1], frozenset(shingles(all_words))), 'complete'


def valid_payload(row):
    required = {'id', 'url', 'question', 'scenario', 'answers', 'evidences'}
    guard(isinstance(row, dict) and required <= row.keys(), 'source_development_field_contract')
    qid = row['id']
    guard((type(qid) is int or isinstance(qid, str) and bool(qid)) and isinstance(row['url'], str) and bool(row['url']),
          'source_development_url_and_id_types')
    guard(all(isinstance(row[f], str) for f in ('question', 'scenario')), 'native_question_and_scenario_types')
    guard(isinstance(row['evidences'], list) and all(isinstance(v, str) for v in row['evidences']), 'native_evidences_field')
    answers = row['answers']
    guard(isinstance(answers, list) and all(isinstance(a, list) and len(a) == 2 and isinstance(a[0], str)
          and (a[1] is None or isinstance(a[1], list)) for a in answers), 'native_answer_condition_shape')


def project_endpoint(row, document):
    if document is None:
        return None, 'document_ineligible'
    scenario, question = normalize(row['scenario']), normalize(row['question'])
    if not scenario or not question:
        return None, 'nonempty_original_scenario_and_question_required'
    if not any(a[0].strip() for a in row['answers']):
        return None, 'author_unanswerable'
    evidence = row['evidences']
    if not evidence:
        return None, 'empty_original_evidence'
    if len(set(evidence)) != len(evidence):
        return None, 'repeated_original_evidence_annotation_string'
    exact = [document.locations.get(e, ()) for e in evidence]
    if any(not hits for hits in exact):
        return None, 'exact_tagged_evidence_missing'
    if any(len(hits) != 1 for hits in exact):
        return None, 'exact_tagged_evidence_occurrence_ambiguous'
    support = frozenset(hits[0] for hits in exact)
    if not support & document.prose:
        return None, 'headings_only_evidence'
    return Endpoint(row['id'], row['url'], question, scenario, support), 'eligible'


class Components:
    def __init__(self, values):
        self.parent = {v: v for v in values}

    def root(self, k):
        while self.parent[k] != k:
            k = self.parent[k]
        return k

    def merge(self, a, b):
        p, q = sorted((self.root(a), self.root(b)))
        self.parent[q] = p


def provenance_groups(docs, raw_q):
    keys = sorted(docs)
    components = Components(keys)
    reasons = Counter()
    for a, b in combinations(keys, 2):
        votes = []
        d, e = docs[a], docs[b]
        if d is not None and e is not None:
            if d.route == e.route:
                votes.append('canonical_url_alias')
            if d.family == e.family:
                votes.append('same_route_or_route_family')
            if d.normalized == e.normalized:
                votes.append('equal_normalized_ordered_whole_doc')
            if min(len(d.shingles), len(e.shingles)) >= 20 and 10 * len(d.shingles & e.shingles) >= 9 * len(d.shingles | e.shingles):
                votes.append('near_copy_full_document')
        if raw_q[a] & raw_q[b]:
            votes.append('same_normalized_question_cross_document')
        if votes:
            components.merge(a, b)
            reasons.update(votes)
    return components, dict(reasons)


def pair_shape(a, b, doc):
    if a.question == b.question:
        return None, 'same_normalized_question'
    if near_scenario(a.scenario, b.scenario):
        return None, 'dependent_scenario_text'
    left = (a.support - b.support) & doc.prose
    right = (b.support - a.support) & doc.prose
    if not left or not right:
        return None, 'one_or_both_exclusive_supports_empty'
    if len(doc.prose - (a.support | b.support)) < 2:
        return None, 'fewer_than_two_unchanged_prose_backgrounds'
    strong = min(len(left), len(right)) >= 2
    def separate_sections(ordinals):
        return len({doc.section_ids[i] for i in ordinals if doc.section_ids[i] >= 0}) >= 2

    return (strong, strong and max(left)-min(left) >= 2 and max(right)-min(right) >= 2,
            strong and separate_sections(left) and separate_sections(right)), 'eligible_strong' if strong else 'eligible_strict_only'


def pair_tie(a, b):
    ids = sorted((json_bytes(a.identifier).decode('ascii'), json_bytes(b.identifier).decode('ascii')))
    return hashlib.sha256(PAIR_SALT + json_bytes([a.url, *ids])).digest()


def qualify(dev_raw, documents_raw, *, scope=NATIVE_SCOPE, parsed_document=None):
    rows = decode(dev_raw)
    n_rows, n_urls, carrier_cap = scope
    guard(isinstance(rows, list) and len(rows) == n_rows, 'exact_development_question_count')
    for row in rows:
        valid_payload(row)
    urls = {r['url'] for r in rows}
    ids = {r['id'] for r in rows}
    guard(len(urls) == n_urls and len(ids) == n_rows, 'exact_development_url_and_unique_id_counts')
    assets, carrier_count, shape = Catalog(documents_raw).index(urls, carrier_cap, parsed_document)
    sources, reasons = {}, Counter()
    for url, raw in assets.items():
        sources[url], result = full_document(url, raw)
        reasons[result] += 1
    raw_query_norm = defaultdict(set)
    endpoints, endpoint_reasons = defaultdict(list), Counter()
    for row in rows:
        question = normalize(row['question'])
        norm_set = raw_query_norm[row['url']]
        if question:
            norm_set.add(question)
        endpoint, result = project_endpoint(row, sources[row['url']])
        endpoint_reasons[result] += 1
        if endpoint is not None:
            endpoints[endpoint.url].append(endpoint)
    components, lineage = provenance_groups(sources, raw_query_norm)
    pair_reasons, choices = Counter(), {}
    docs_strict, docs_strong = set(), set()
    for url, on_doc in endpoints.items():
        for a, b in combinations(on_doc, 2):
            shape_bits, result = pair_shape(a, b, sources[url])
            pair_reasons[result] += 1
            if shape_bits is None:
                continue
            strong, nonadjacent, different_section = shape_bits
            docs_strict.add(url)
            if strong:
                docs_strong.add(url)
            component = components.root(url)
            rank = (not strong, pair_tie(a, b))
            if component not in choices or rank < choices[component][0]:
                choices[component] = rank, (strong, nonadjacent, different_section)
    strict = len(choices)
    strong = sum(bits[0] for _, bits in choices.values())
    return {
        'phase': 'original_publisher_development_annotation_geometry_only',
        'question_rows': n_rows, 'distinct_raw_development_document_urls': n_urls,
        'shared_document_carrier_indexed_records': carrier_count, 'shared_document_carrier_layout': shape,
        'development_document_contents_decoded': len(assets), 'non_development_document_contents_decoded': 0,
        'document_source_counts': dict(reasons), 'development_endpoint_counts': dict(endpoint_reasons),
        'same_document_pair_filter_counts': dict(pair_reasons), 'lineage_document_pair_link_counts': lineage,
        'conservative_development_document_components': len({components.root(url) for url in urls}),
        'documents_with_strict_pair_before_component_cap': len(docs_strict),
        'documents_with_strong_pair_before_component_cap': len(docs_strong),
        'selected_one_pair_per_component': True, 'strict_component_count': strict, 'strong_component_count': strong,
        'strong_nonadjacent_selected_components': sum(bits[1] for _, bits in choices.values()),
        'strong_different_section_selected_components': sum(bits[2] for _, bits in choices.values()),
        'strict_minimum': STRICT_MIN, 'strong_minimum': STRONG_MIN,
        'development_geometry_gate_passed': strict >= STRICT_MIN and strong >= STRONG_MIN,
        'publisher_scenario_parentage_and_prior_source_exclusion': 'unresolved_outside_text_proxy',
        'official_train_or_test_question_members_opened': False,
        'native_assessment_or_models_authorized_by_this_receipt': False,
    }


def verify_stage(expected_sha):
    manifest = ROOT / 'E566_STAGE.sha256'
    raw = manifest.read_bytes()
    guard(re.fullmatch('[0-9a-f]{64}', expected_sha) is not None and sha256(raw) == expected_sha, 'source_stage_pin')
    expected = {'PROSPECTIVE_E566.md', 'SOURCE_PINS_E566.json', 'qualify_e566.py', 'fixture_e566.py',
                'GENERATED_E566.safe.json', 'README.md'}
    seen = set()
    for line in raw.decode('ascii').splitlines():
        parts = line.split('  ', maxsplit=1)
        guard(len(parts) == 2 and parts[1] in expected and parts[1] not in seen, 'source_stage_member_names')
        pin, member = parts
        path = ROOT / member
        guard(path.resolve(strict=True) == path and sha256(path.read_bytes()) == pin, 'source_stage_member_pin')
        seen.add(member)
    guard(seen == expected, 'exact_source_stage_roster')
    source = decode((ROOT / 'SOURCE_PINS_E566.json').read_bytes())
    guard(source['study'] == STUDY and source['commit'] == COMMIT and
          source['exact_native_body_bytes_total'] == sum(n for n, _ in PINS.values()) and
          {key: (entry['bytes'], entry['git_blob_sha1']) for key, entry in source['assets'].items()} == PINS,
          'exact_compiled_publisher_source_pins')
    return source


def new_output(path, wire):
    guard(path.is_absolute() and path.parent == path.parent.resolve(strict=True), 'canonical_owner_output')
    adj = path.parent.stat()
    guard(stat.S_ISDIR(adj.st_mode) and adj.st_uid == os.getuid() and not adj.st_mode & 0o077, 'owner_only_output_directory')
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), 'wb') as file:
        file.write(wire)
        file.flush()
        os.fsync(file.fileno())
    return sha256(wire)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-sha256', required=True)
    p.add_argument('--development-questions', type=Path, required=True)
    p.add_argument('--shared-document-carrier', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    try:
        verify_stage(a.stage_sha256)
        receipt = {'study': STUDY, 'stage_sha256': a.stage_sha256, 'publisher_commit': COMMIT,
                   'protocol_sha256': sha256((ROOT / 'PROSPECTIVE_E566.md').read_bytes()),
                   'source_pins_sha256': sha256((ROOT / 'SOURCE_PINS_E566.json').read_bytes()),
                   'native_assessment_or_models_authorized_by_this_receipt': False}
        try:
            dev = sealed_bytes(a.development_questions, PINS['development_questions'])
            docs = sealed_bytes(a.shared_document_carrier, PINS['shared_document_carrier'])
            receipt['verified_publisher_objects'] = {
                key: {'bytes': PINS[key][0], 'git_blob_sha1': PINS[key][1], 'sha256': sha256(raw)}
                for key, raw in (('development_questions', dev), ('shared_document_carrier', docs))}
            receipt['result'] = qualify(dev, docs)
            receipt['status'] = 'count_complete'
        except (SourceStop, OSError) as error:
            receipt['status'] = 'typed_source_stop'
            receipt['stop_code'] = str(error) if isinstance(error, SourceStop) else 'owner_input_unavailable'
        print(new_output(a.output, json_bytes(receipt)))
    except (SourceStop, OSError, UnicodeError, ValueError, KeyError) as error:
        status = str(error) if isinstance(error, SourceStop) else 'owner_input_or_output_unavailable'
        raise SystemExit('e566-' + status) from None
    if receipt['status'] == 'typed_source_stop':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
