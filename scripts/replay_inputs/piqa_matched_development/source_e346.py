"""Authenticate only the pinned public PIQA validation prompt blob."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from contextlib import closing, contextmanager
from hashlib import sha1, sha256
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import re
import signal
import ssl
from unicodedata import normalize


HERE = Path(__file__).resolve().parent
PROTOCOL = 'efc7d58510c73060eb90ec0d5d5e0a102c7bd9ce16f7e178880855d2b4b85872'
SOURCE = '4b48ac988e9ceb292331c4af2bcd7dd9f66d5a69dfa5b6908812b21b8d93fff4'
STUDY = 'kam-e346-piqa-author-validation-v1'
MAX_WIRE = 520000
AUTHORIZATION = 'owner-local-piqa-author-validation-prompts-only'
WORD = re.compile(r'[^\W_]+', re.UNICODE)
FIELDS = ('goal', 'sol1', 'sol2')


class Stop(ValueError):
    pass


def require(condition, boundary):
    if not condition:
        raise Stop(boundary)


def digest(raw):
    return sha256(raw).hexdigest()


def decode(blob):
    def pairs(raw):
        doc = {}
        for name, value in raw:
            require(name not in doc, 'duplicate_JSON_key')
            doc[name] = value
        return doc

    def invalid_constant(_):
        raise Stop('nonfinite_JSON_constant')

    return json.loads(blob.decode('utf-8', 'strict'), object_pairs_hook=pairs, parse_constant=invalid_constant)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def lock():
    root = HERE / 'SOURCE_E346.json'
    raw = root.read_bytes()
    require(digest(raw) == SOURCE and digest((HERE / 'PROSPECTIVE_E346.md').read_bytes()) == PROTOCOL,
            'immutable_source_design_changed')
    return decode(raw)


def git_object_digest(wire):
    return sha1(b'blob ' + str(len(wire)).encode('ascii') + b'\0' + wire).hexdigest()


@contextmanager
def exact_deadline():
    def alarm(_number, _stack):
        raise Stop('publisher_full_request_timeout')

    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    require(remaining == 0 and interval == 0, 'strict_request_deadline_unavailable')
    previous = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 12)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def connect(host):
    return HTTPSConnection(host, 443, timeout=12, context=ssl.create_default_context())


def read_prompts(config, factory=connect):
    host = config['authority']
    entry = config['objects']['prompts']
    route = '/' + '/'.join((config['author_repo'], config['revision'], entry['path']))
    require(host == 'raw.githubusercontent.com' and
            route == '/ybisk/ybisk.github.io/21edab439af693b961be2f069e8690a88d3b4e37/piqa/data/valid.jsonl',
            'registered_publisher_prompt_route_changed')
    with exact_deadline(), closing(factory(host)) as connection:
        connection.request('GET', route, headers={'Accept-Encoding': 'identity',
                           'User-Agent': 'KAM-PIQA-Author-Validation/1.0', 'Connection': 'close'})
        with closing(connection.getresponse()) as response:
            require(response.status == 200 and not response.headers.get_all('Location', []),
                    'unexpected_publisher_status_or_redirect')
            require(response.headers.get_all('Content-Encoding', []) in ([], ['identity']) and
                    not response.headers.get_all('Content-Range', []), 'unregistered_wire_representation')
            lengths = response.headers.get_all('Content-Length', [])
            require(lengths in ([], [str(entry['size_bytes'])]), 'pinned_length_header_changed')
            checked = response.read(entry['size_bytes'] + 1)
    require(0 < entry['size_bytes'] <= MAX_WIRE and len(checked) == entry['size_bytes'] and
            git_object_digest(checked) == entry['git_blob_sha1'], 'authentic_git_blob_confirmation_failed')
    return checked


def words(text):
    return tuple(WORD.findall(normalize('NFKC', text).casefold()))


def panel(wire, expected_count):
    require(wire.endswith(b'\n') and b'\0' not in wire, 'native_line_boundary_changed')
    lines = wire.splitlines()
    require(len(lines) == expected_count and all(0 < len(line) <= 64000 for line in lines),
            'validated_prompt_row_count_or_byte_bound_changed')
    rows = []
    for i, line in enumerate(lines):
        source = decode(line)
        require(type(source) is dict and set(source) == set(FIELDS) and
                all(type(source[k]) is str and 0 < len(source[k]) <= 16000 and source[k].strip() and
                    '\x00' not in source[k] for k in FIELDS), 'original_PIQA_prompt_schema_failed')
        require(source['sol1'] != source['sol2'], 'duplicate_original_options')
        rows.append({'ordinal': i, **source})
    return rows


def records(rows):
    return [(('goal', words(row['goal'])), ('choices', tuple(sorted((words(row['sol1']), words(row['sol2']))))))
            for row in rows]


def group_members(rows):
    signatures = records(rows)
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    previous = {}
    for i, row in enumerate(signatures):
        for token in row:
            if token in previous:
                a, b = root(i), root(previous[token])
                parents[max(a, b)] = min(a, b)
            previous[token] = i
    bags = defaultdict(list)
    for i in range(len(rows)):
        bags[root(i)].append(i)
    one = sorted(bags.values())

    lookup = defaultdict(list)
    for i, row in enumerate(signatures):
        for key in row:
            lookup[key].append(i)
    unseen, repeated = set(range(len(rows))), set()
    two = []
    for start in range(len(rows)):
        if start not in unseen:
            continue
        queue = deque([start])
        unseen.remove(start)
        connected = []
        while queue:
            index = queue.popleft()
            connected.append(index)
            for key in signatures[index]:
                if key in repeated:
                    continue
                repeated.add(key)
                for neighbor in lookup[key]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        queue.append(neighbor)
        two.append(sorted(connected))
    require(one == sorted(two), 'independent_label_blind_group_algorithms_disagree')
    return one


def seal(path, payload):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    return digest(payload)


def run(output, *, factory=connect):
    config = lock()
    output.mkdir(mode=0o700)
    try:
        original = read_prompts(config, factory)
        selected = panel(original, config['validation_rows'])
        groups = group_members(selected)
        pins = {'prompt_blob_sha256': seal(output / 'validation-prompts.owner.jsonl', original),
                'group_matrix_sha256': seal(output / 'duplicate-groups.owner.json', encode(groups))}
        summary = {'study': STUDY, 'status': 'author_validation_prompts_qualified',
                   'protocol_sha256': PROTOCOL, 'source_lock_sha256': SOURCE, 'raw_prompt_bytes': len(original),
                   'revision': config['revision'], 'authenticated_git_blob_sha1': git_object_digest(original),
                   'official_order_projection_sha256': digest(encode(selected)),
                   'validation_rows': len(selected), 'duplicate_groups': len(groups),
                   'max_duplicate_group_rows': max(map(len, groups)), 'independent_grouping_agreed': True,
                   'normalized_option_collisions': sum(words(row['sol1']) == words(row['sol2']) for row in selected),
                   'prompt_requests': 1, 'validation_key_reads': 0, 'training_objects': 0, 'test_objects': 0,
                   'raw_rows_printed_or_shared': False, **pins}
    except (Stop, ValueError, OSError, HTTPException) as failure:
        summary = {'study': STUDY, 'status': 'author_validation_prompt_source_stopped',
                   'reason': str(failure) if isinstance(failure, Stop) else 'transport_or_serialization_unavailable',
                   'validation_key_reads': 0, 'training_objects': 0, 'test_objects': 0,
                   'raw_rows_printed_or_shared': False}
    pin = seal(output / 'source.safe.json', encode(summary))
    return pin, summary['status']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--authorization', required=True)
    args = cli.parse_args()
    if args.authorization != AUTHORIZATION:
        raise SystemExit('This scope requires approval for the exact public validation prompt object.')
    os.umask(0o077)
    checksum, status = run(args.output)
    print(status, checksum, flush=True)
    raise SystemExit(0 if status == 'author_validation_prompts_qualified' else 2)
