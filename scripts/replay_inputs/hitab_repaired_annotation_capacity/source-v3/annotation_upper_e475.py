"""Owner-local count-only qualification of the repaired, immutable HiTab annotation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from fractions import Fraction
from hashlib import sha1, sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import unicodedata

ROOT = Path(__file__).resolve().parent
STUDY = 'kam-hitab-source-capacity-e475-v1'
PROTOCOL = '2a674322621a1da563e9584590e4dd7b11768b7d8650cbaa4f5a84193e08481e'
LOCK = 'ad9c7112f5f99d3839cb6b45da7e1fc8967b1f195eaa3e7c947bcf1e34b0b85b'
REVISION = 'd179602662b490249baf068a76fbe4137029126e'
RAW_PATH = 'data/test_samples_qualitycheck.jsonl'
OBJECT_BYTES = 1203596
BLOB = 'f5a9e655fd99d05adeef0ea1fba69161b5971e3f'
RAW_ETAG = '39cd2a31190b68d65812aed3dffc640f868ac82bb9b94ad628917737bb6ee7fb'
RAW_MEDIA = 'text/plain; charset=utf-8'
FIELDS = {'id', 'table_id', 'table_source', 'sentence_id', 'sub_sentence_id', 'sub_sentence', 'question', 'answer',
          'aggregation', 'linked_cells', 'answer_formulas', 'reference_cells_map'}
REQUIRED = {'id', 'table_id', 'table_source', 'question'}
SOURCES = {'nsf', 'statcan'}
EXACT_FORMULA = re.compile(r'\s*(?:(\$?[A-Z]{1,3}\$?[1-9][0-9]{0,5})(?![A-Z0-9])|([A-Z][A-Z_0-9]{0,15})|'
                           r'([0-9]{1,16}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})|([+\-*/%,():]))')
REF = re.compile(r'([A-Z]{1,3})([1-9][0-9]{0,5})\Z')
COORD = re.compile(r'\((0|[1-9][0-9]{0,3}),[ \t]?(0|[1-9][0-9]{0,3})\)\Z')
NUMBER_TEXT = re.compile(r'[+\-]?[0-9]{1,20}(?:\.[0-9]{1,16})?\Z')
FUNCS = {'SUM', 'AVERAGE', 'MIN', 'MAX', 'COUNT'}
BASIC = {'SUM', 'AVERAGE'}
PINS = re.compile(r'[0-9a-f]{64}\Z')
MAX_REF = 1024
ROSTER = {'SOURCE_LOCK_E475.json', 'PROSPECTIVE_E475.md', 'README.md', 'annotation_upper_e475.py',
          'fetch_annotation_e475.py', 'fixture_e475.py', 'GENERATED_E475.safe.json'}


class Stop(ValueError):
    """A fixed aggregate-safe refusal."""


class Exclusion(ValueError):
    """An adjudicated annotation disposition included in the full denominator."""


def need(ok, reason):
    if not ok:
        raise Stop(reason)


def qualify(ok, reason):
    if not ok:
        raise Exclusion(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def git_blob(raw):
    return sha1(f'blob {len(raw)}\0'.encode('ascii') + raw).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')


def normalized(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def source_text(value, max_length):
    return type(value) is str and 0 < len(value) <= max_length and bool(value.strip()) and all(
        c != '\0' and not 0xd800 <= ord(c) <= 0xdfff for c in value)


def strict_json(raw):
    def distinct(pairs):
        out = {}
        for key, val in pairs:
            need(key not in out, 'duplicate-json-field')
            out[key] = val
        return out

    def no_constant(_):
        raise Stop('non-finite-json-token')

    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=distinct, parse_float=Decimal, parse_constant=no_constant)
    except (UnicodeError, json.JSONDecodeError, DecimalException, RecursionError):
        raise Stop('source-jsonl-encoding-or-grammar') from None


def exact_value(value):
    if type(value) is str:
        qualify(NUMBER_TEXT.fullmatch(value) is not None, 'nonnumeric-value')
        value = Decimal(value)
    qualify(type(value) in (int, Decimal), 'nonnumeric-value')
    if type(value) is Decimal:
        qualify(value.is_finite() and len(value.as_tuple().digits) <= 36 and abs(value.as_tuple().exponent) <= 36,
                'numeric-width')
    qualify(abs(value) <= 10**20, 'numeric-width')
    return Fraction(value)


def coord(value):
    matched = COORD.fullmatch(value) if type(value) is str else None
    qualify(matched is not None, 'coordinate-shape')
    point = tuple(map(int, matched.groups()))
    qualify(max(point) < 4096, 'coordinate-bound')
    return point


def canonical_ref(value):
    return value.replace('$', '')


def key_ref(value):
    ref = canonical_ref(value)
    match = REF.fullmatch(ref)
    qualify(match is not None, 'reference-map-key')
    c, y = match.groups()
    x = 0
    for char in c:
        x = 26*x + (ord(char)-64)
    qualify(x <= 16384, 'unbounded-excel-reference')
    return int(y), x


def reference_name(row, col):
    chars = ''
    while col:
        col, cur = divmod(col-1, 26)
        chars = chr(cur+65) + chars
    return f'{chars}{row}'


def range_references(a, b):
    left, right = key_ref(a), key_ref(b)
    y0, y1 = sorted((left[0], right[0]))
    x0, x1 = sorted((left[1], right[1]))
    qualify((y1-y0+1)*(x1-x0+1) <= MAX_REF, 'range-expansion-bound')
    return tuple(reference_name(y, x) for y in range(y0, y1+1) for x in range(x0, x1+1))


def formula_tokens(formula):
    qualify(type(formula) is str and 1 < len(formula) <= 2048 and formula.startswith('='), 'formula-envelope')
    formula = formula[1:].strip()
    tokens, i = [], 0
    while i < len(formula):
        token = EXACT_FORMULA.match(formula, i)
        qualify(token is not None and len(tokens) < 128, 'unsupported-formula-token')
        kind = token.lastindex
        value = token.group(kind)
        tokens.append((kind, canonical_ref(value) if kind == 1 else value))
        i = token.end()
    return tokens


class Formula:
    def __init__(self, formula):
        self.tokens = formula_tokens(formula)
        self.at = 0
        self.counted = 0
        self.basic = True
        self.used = set()

    def seen(self, value):
        return self.at < len(self.tokens) and self.tokens[self.at][1] == value

    def take(self, *kinds):
        qualify(self.at < len(self.tokens) and self.tokens[self.at][0] in kinds, 'unsupported-formula-grammar')
        tok = self.tokens[self.at]
        self.at += 1
        return tok

    def expect(self, value):
        qualify(self.seen(value), 'unsupported-formula-grammar')
        return self.take(4)[1]

    def ref(self, name):
        key_ref(name)
        self.used.add(name)
        self.counted += 1
        qualify(self.counted <= MAX_REF, 'total-operand-budget')
        return ('ref', name)

    def expression(self):
        result = self.product()
        while self.seen('+') or self.seen('-'):
            symbol = self.take(4)[1]
            result = (symbol, result, self.product())
        return result

    def product(self):
        result = self.unary()
        while self.seen('*') or self.seen('/'):
            symbol = self.take(4)[1]
            result = (symbol, result, self.unary())
        return result

    def unary(self):
        if self.seen('+') or self.seen('-'):
            symbol = self.take(4)[1]
            return ('sign' + symbol, self.unary())
        result = self.atom()
        if self.seen('%'):
            self.take(4)
            result = ('percent', result)
        return result

    def atom(self):
        kind, value = self.take(1, 2, 3, 4)
        if kind == 1:
            return self.ref(value)
        if kind == 3:
            return ('constant', Fraction(Decimal(value)))
        if kind == 4:
            qualify(value == '(', 'unsupported-formula-grammar')
            result = self.expression()
            self.expect(')')
            return result
        qualify(value in FUNCS, 'unsupported-function-or-result-only-type')
        self.basic = self.basic and value in BASIC
        self.expect('(')
        args = []
        while True:
            if (self.at + 2 < len(self.tokens) and self.tokens[self.at][0] == 1
                    and self.tokens[self.at+1] == (4, ':') and self.tokens[self.at+2][0] == 1):
                a = self.take(1)[1]
                self.expect(':')
                b = self.take(1)[1]
                args.extend(self.ref(name) for name in range_references(a, b))
            else:
                args.append(self.expression())
            if not self.seen(','):
                break
            self.expect(',')
        self.expect(')')
        return ('function', value, tuple(args))

    def parse(self):
        tree = self.expression()
        qualify(self.at == len(self.tokens) and self.used, 'incomplete-formula-or-no-references')
        return tree


def run_expression(tree, values):
    op, *args = tree
    if op == 'ref':
        return values[args[0]]
    if op == 'constant':
        return args[0]
    if op in ('sign+', 'sign-', 'percent'):
        value = run_expression(args[0], values)
        return {'sign+': value, 'sign-': -value, 'percent': value/100}[op]
    if op == 'function':
        method, items = args
        seq = [run_expression(x, values) for x in items]
        if method == 'COUNT':
            return Fraction(len(seq))
        if method == 'MIN':
            return min(seq)
        if method == 'MAX':
            return max(seq)
        return sum(seq) if method == 'SUM' else sum(seq)/len(seq)
    x, y = (run_expression(arg, values) for arg in args)
    if op == '/':
        qualify(y != 0, 'division-by-zero')
        result = x/y
    else:
        result = {'+': x+y, '-': x-y, '*': x*y}[op]
    qualify(result.numerator.bit_length() <= 4096 and result.denominator.bit_length() <= 4096, 'computed-arithmetic-budget')
    return result


@dataclass(frozen=True)
class Assessment:
    status: str
    operands: frozenset = frozenset()
    basic: bool = False


def formula_join(row):
    try:
        formulas = row.get('answer_formulas')
        qualify(type(formulas) is list and len(formulas) == 1, 'missing-or-multiple-formulas')
        parser = Formula(formulas[0])
        tree = parser.parse()
        if tree[0] == 'ref':
            return Assessment('direct-reference-or-result-cell-only')
        answer = row.get('answer')
        qualify(type(answer) is list and len(answer) == 1, 'missing-or-multiple-targets')
        target = exact_value(answer[0])
        links = row.get('linked_cells')
        qualify(type(links) is dict and type(links.get('quantity_link')) is dict, 'missing-quantity-links')
        fields = links['quantity_link'].get('[ANSWER]')
        qualify(type(fields) is dict and 0 < len(fields) <= MAX_REF, 'missing-numeric-answer-operand-links')
        cells = {}
        for key, val in fields.items():
            point = coord(key)
            qualify(point not in cells, 'duplicate-normalized-operand-coordinate')
            cells[point] = exact_value(val)
        references = row.get('reference_cells_map')
        qualify(type(references) is dict and 0 < len(references) <= MAX_REF, 'reference-map-shape')
        refmap = {}
        for key, val in references.items():
            name = canonical_ref(key)
            key_ref(name)
            qualify(name not in refmap, 'duplicate-normalized-excel-reference')
            refmap[name] = coord(val)
        qualify(parser.used <= refmap.keys(), 'missing-expanded-formula-reference')
        mapped = {refmap[key] for key in parser.used}
        qualify(len(mapped) == len(parser.used) and mapped == cells.keys(), 'operand-map-and-answer-quantity-links-disagree')
        values = {name: cells[refmap[name]] for name in parser.used}
        number = run_expression(tree, values)
        tol = max(Fraction(5, 10**10), abs(target) * Fraction(5, 10**9))
        qualify(abs(number-target) <= tol, 'computed-target-disagrees-with-repaired-annotation')
        return Assessment('computed-exact-author-join', frozenset(mapped), parser.basic)
    except Exclusion as e:
        return Assessment(str(e))


def identifier(value):
    return ((type(value) is int and 0 <= value < 10**40) or source_text(value, 256))


def pair_inventory(cells):
    any_count = strong_count = 0
    for a, b in combinations(cells, 2):
        left, right = len(a-b), len(b-a)
        any_count += left >= 1 and right >= 1
        strong_count += left >= 2 and right >= 2
    return any_count, strong_count


def analyze(raw, ordinary_min=200, strong_min=60):
    need(0 < len(raw) <= 2_000_000 and not raw.startswith(b'\xef\xbb\xbf') and b'\0' not in raw,
         'source-jsonl-wire-envelope')
    lines = raw.split(b'\n')
    if lines[-1] == b'':
        lines.pop()
    need(0 < len(lines) <= 5000 and all(0 < len(line) <= 65_536 and line.strip() for line in lines), 'source-jsonl-line-bound')
    tables, table_sources, known_ids = defaultdict(lambda: defaultdict(list)), {}, set()
    totals, reasons, source_per_table = Counter(), Counter(), Counter()
    for line in lines:
        row = strict_json(line)
        need(type(row) is dict and REQUIRED <= row.keys() <= FIELDS, 'repaired-annotation-row-schema')
        question = row['question']
        if type(question) is list and len(question) == 1:
            question = question[0]
        need(identifier(row['id']) and identifier(row['table_id']) and source_text(row['table_source'], 256)
             and source_text(question, 8192), 'annotation-identifier-source-or-question-type')
        qid, table = str(row['id']), str(row['table_id'])
        need(qid not in known_ids, 'duplicate-authored-question-id')
        known_ids.add(qid)
        source = normalized(row['table_source'])
        need(bool(source) and table_sources.setdefault(table, source) == source, 'one-table-id-mixed-publisher-source')
        key = normalized(question)
        need(bool(key), 'normalized-question-empty')
        bucket = source if source in SOURCES else 'other-source'
        totals[bucket] += 1
        assessed = formula_join(row) if source in SOURCES else Assessment('excluded-other-source')
        reasons[bucket, assessed.status] += 1
        tables[table][key].append(assessed)
    by_source = {s: Counter() for s in (*sorted(SOURCES), 'other-source')}
    for table, rows in tables.items():
        source = table_sources[table]
        bucket = source if source in SOURCES else 'other-source'
        source_per_table[bucket] += 1
        stats = by_source[bucket]
        stats['tables_with_two_distinct_questions'] += len(rows) >= 2
        if source not in SOURCES:
            continue
        each, basic = [], []
        for row in rows.values():
            stats['repeated_normalized_question_groups'] += len(row) > 1
            eligible = {record.operands for record in row if record.operands}
            if not eligible:
                continue
            if len(eligible) != 1 or any(not record.operands for record in row):
                stats['ambiguous_normalized_question_groups'] += 1
                continue
            support, = eligible
            each.append(support)
            if all(record.basic for record in row):
                basic.append(support)
                stats['basic_computed_wordings'] += 1
            stats['computed_wordings'] += 1
        for track, eligible in (('exact_computed', each), ('basic_arithmetic', basic)):
            pairs, strong = pair_inventory(eligible)
            stats[f'{track}_total_valid_pairs'] += pairs
            stats[f'{track}_total_strong_pairs'] += strong
            stats[f'{track}_tables_with_ordinary_pair'] += pairs > 0
            stats[f'{track}_tables_with_strong_pair'] += strong > 0
    scopes = {name: {'annotation_rows': totals[name], 'table_ids': source_per_table[name],
                     'row_dispositions': {status: n for (source, status), n in sorted(reasons.items()) if source == name},
                     **by_source[name]} for name in by_source}
    stat_all = by_source['statcan'] + by_source['nsf']
    ordinary = stat_all['exact_computed_tables_with_ordinary_pair']
    strong = stat_all['exact_computed_tables_with_strong_pair']
    return {'full_repaired_role': {'annotation_rows': len(lines), 'table_ids': len(tables)},
            'by_publisher_source': scopes,
            'loose_primary_two_question_table_upper': stat_all['tables_with_two_distinct_questions'],
            'ordinary_exact_computed_table_upper': ordinary, 'strong_exact_computed_table_upper': strong,
            'ordinary_basic_arithmetic_table_upper': stat_all['basic_arithmetic_tables_with_ordinary_pair'],
            'strong_basic_arithmetic_table_upper': stat_all['basic_arithmetic_tables_with_strong_pair'],
            'ordinary_required': ordinary_min, 'strong_required': strong_min,
            'annotation_upper_bound_gate_met': ordinary >= ordinary_min and strong >= strong_min,
            'final_report_family_gate_verified': False, 'raw_tables_or_exposure_opened': False}


def locked_stage(expected):
    raw = (ROOT/'E475_STAGE.sha256').read_bytes()
    need(type(expected) is str and PINS.fullmatch(expected) and digest(raw) == expected, 'exact-stage-manifest')
    included = {}
    for line in raw.decode('ascii').splitlines():
        pin, label = line.split('  ', 1)
        path = ROOT / label
        need(label in ROSTER and label not in included and path.is_file() and path == path.resolve()
             and PINS.fullmatch(pin) and digest(path.read_bytes()) == pin, 'exact-stage-source-digests')
        included[label] = pin
    need(included.keys() == ROSTER and included['SOURCE_LOCK_E475.json'] == LOCK
         and included['PROSPECTIVE_E475.md'] == PROTOCOL, 'exact-stage-and-protocol-roster')


def owner_read(path, size):
    need(path.is_absolute() and path.parent == path.parent.resolve(), 'canonical-owner-input-path')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600
             and info.st_size == size, 'owner-file-mode-or-exact-size')
        raw = stream.read(size+1)
    need(len(raw) == size, 'bounded-source-body-stability')
    return raw


def owner_write(path, raw):
    need(path.is_absolute() and path.parent == path.parent.resolve(), 'canonical-owner-output-path')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def check_body(raw, expected_bytes=OBJECT_BYTES, blob=BLOB):
    need(len(raw) == expected_bytes and git_blob(raw) == blob, 'immutable-body-byte-count-or-git-blob')


def create_receipt(args):
    locked_stage(args.stage_sha256)
    raw = owner_read(args.annotation, OBJECT_BYTES)
    check_body(raw)
    values = analyze(raw)
    result = encode({'study': STUDY, 'phase': 'annotation-only', 'publisher_role': 'publisher-qualitycheck-test',
                     'repo_revision': REVISION, 'source_git_blob_sha1': BLOB, 'source_bytes': OBJECT_BYTES,
                     'source_sha256': digest(raw), 'stage_sha256': args.stage_sha256, 'protocol_sha256': PROTOCOL,
                     'source_lock_sha256': LOCK, 'count_only': True, 'native_rows_outputs': 0, 'census': values})
    owner_write(args.output, result)
    return digest(result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--stage-sha256', required=True)
    p.add_argument('--annotation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    try:
        print(create_receipt(p.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise SystemExit('E475 annotation-only qualification stopped before output.') from None


if __name__ == '__main__':
    main()
