"""Bounded source-only WikiText qualification. No networking, fitting, or scoring."""

import argparse
from dataclasses import dataclass
import hashlib
import html
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata


HEADING = re.compile(r'^[ \t]*=[ \t]+([^=\s].*?)[ \t]+=[ \t]*(?:\r?\n)?$')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
NATIVE_REGISTRY_COUNTS = {'e209_historical_inventory_union': 45079, 'e209_scored_original_titles': 480}
NATIVE_PRIOR_HEADING_FLOORS = {'prior_train': 3829, 'prior_validation': 31, 'prior_test': 25}
NATIVE_LOCK_SHA = 'd5044a618d93c4e248f3cdc26cd5a98d9c95f6c8c52e0909d8e34d94bcce986f'
SOURCE_ROLES = ('prior_train', 'prior_validation', 'prior_test', 'candidate')
FIT_DIR = 'fit-private'
HELD_DIR = 'held-private'


def need(predicate, message):
    if not predicate:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).digest()


def canonical_json(obj):
    return (json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(',', ':')) + '\n').encode()


def normalized_text(text):
    return ' '.join(unicodedata.normalize('NFKC', html.unescape(text)).casefold().split())


def title_digest(title):
    clean = unicodedata.normalize('NFKC', html.unescape(title).replace('_', ' ')).casefold()
    return canonical_title_digest(' '.join(clean.split()))


def canonical_title_digest(normalized):
    return sha(b'kam-e243/normalized-title-v1\0' + normalized.encode())


def body_digest(body):
    return sha(b'kam-e243/normalized-body-v1\0' + normalized_text(body.decode()).encode())


def duplicatesafe_json(data):
    def unique(items):
        fields = dict(items)
        need(len(items) == len(fields), 'duplicate JSON key')
        return fields
    return json.loads(data, object_pairs_hook=unique)


@dataclass(frozen=True)
class Article:
    ordinal: int
    title_sha: bytes
    body_sha: bytes
    raw_sha: bytes
    body: bytes


class ArticleParser:
    def __init__(self, rows, byte_cap, keep_last):
        self.rows = rows
        self.byte_cap = byte_cap
        self.keep_last = keep_last
        self.decoded_bytes = 0
        self.leading_bytes = 0
        self.terminal_articles_dropped = 0
        self.top_level_headings = 0

    def physical_lines(self):
        pending = ''
        for row in self.rows:
            need(isinstance(row, str), 'non-string or null source row')
            self.decoded_bytes += len(row.encode())
            need(self.decoded_bytes <= self.byte_cap, 'source decoded byte cap exceeded')
            if not row:
                continue
            fragments = row.split('\n')
            for fragment in fragments[:-1]:
                yield pending + fragment + '\n'
                pending = ''
            pending += fragments[-1]
        if pending:
            yield pending

    def __iter__(self):
        title_sha = None
        body = bytearray()
        for line in self.physical_lines():
            match = HEADING.fullmatch(line)
            if match:
                if title_sha is not None:
                    yield self.article(title_sha, body)
                self.top_level_headings += 1
                title_sha = title_digest(match[1])
                body.clear()
            elif title_sha is None:
                self.leading_bytes += len(line.encode())
            else:
                body.extend(line.encode())
        if title_sha is not None:
            if self.keep_last:
                yield self.article(title_sha, body)
            else:
                self.terminal_articles_dropped = 1

    def article(self, title_sha, body):
        raw = bytes(body)
        return Article(self.top_level_headings - 1, title_sha, body_digest(raw), sha(raw), raw)

    def counts(self):
        return {
            'decoded_bytes': self.decoded_bytes,
            'leading_fragment_bytes': self.leading_bytes,
            'top_level_headings': self.top_level_headings,
            'terminal_articles_dropped': self.terminal_articles_dropped,
        }


def window_ranges(body, width):
    return range(0, len(body) - width + 1, width)


def file_attest(path, expected):
    need(path.stat().st_size == expected['bytes'], 'archive size mismatch')
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            count += len(chunk)
            need(count <= expected['bytes'], 'archive size changed during read')
            digest.update(chunk)
    need(count == expected['bytes'] and digest.hexdigest() == expected['sha256'], 'archive byte lock mismatch')
    return {'size': count, 'sha256': digest.hexdigest()}


def projection_titles(path, expected_sha, lock):
    need(SHA256.fullmatch(expected_sha) is not None, 'invalid opaque projection pin')
    need(path.stat().st_size <= 8 << 20, 'opaque title projection cap exceeded')
    data = path.read_bytes()
    need(sha(data).hex() == expected_sha, 'opaque title projection lock mismatch')
    projection = duplicatesafe_json(data)
    need(isinstance(projection, dict) and set(projection) == {'schema', 'registries'}, 'invalid projection schema')
    need(projection['schema'] == 'kam-e243-normalized-title-digests-v1', 'wrong projection version')
    registries = projection['registries']
    need(set(registries) == set(lock['required_prior_title_projection_names']), 'missing or extra opaque registry')
    titles = set()
    counts = {}
    for name, registry in registries.items():
        need(set(registry) == {'prior_public_receipt_sha256', 'title_digests'}, 'invalid opaque registry fields')
        need(registry['prior_public_receipt_sha256'] == lock['required_prior_title_projection_commitments'][name], 'wrong prior receipt')
        digests = registry['title_digests']
        need(isinstance(digests, list) and digests and all(isinstance(item, str) and SHA256.fullmatch(item) for item in digests), 'invalid prior title digests')
        need(digests == sorted(set(digests)), 'registry must be unique and sorted')
        titles.update(bytes.fromhex(item) for item in digests)
        counts[name] = len(digests)
    return titles, counts


def parquet_rows(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    need(schema.names == ['text'] and (pa.types.is_string(schema.field('text').type) or
         pa.types.is_large_string(schema.field('text').type)), 'unexpected publisher Parquet schema')
    for batch in parquet.iter_batches(batch_size=1024, columns=['text'], use_threads=False):
        yield from batch.column(0).to_pylist()


def group_articles(articles):
    parent = list(range(len(articles)))
    seen = {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, article in enumerate(articles):
        for key in (('title', article.title_sha), ('body', article.body_sha)):
            previous = seen.setdefault(key, index)
            parent[find(index)] = find(previous)
    groups = {}
    for index, article in enumerate(articles):
        groups.setdefault(find(index), []).append(article)
    return tuple(groups.values())


def component_id(group):
    members = sorted({item.title_sha + item.body_sha for item in group})
    return sha(b'kam-e243/article-component-v1\0' + b''.join(members))


def qualify(streams, lock, projected_titles, prior_heading_floors=None):
    need(set(streams) == set(SOURCE_ROLES), 'incorrect role files')
    domain = lock['domain'].encode() + b'\0'
    width = lock['physical_train_window_bytes']
    count = lock['associated_eval_components_each']
    train_floor = lock['minimum_unique_train_windows']
    title_reservations = set(projected_titles)
    title_reservations.update(title_digest(title) for title in lock['additional_public_preview_title_names'])
    reserved_bodies = set()
    reserved_windows = set()
    parser_receipts = {}
    for source in SOURCE_ROLES[:-1]:
        parser = ArticleParser(streams[source], lock['max_source_decoded_bytes_per_shard'], keep_last=True)
        for item in parser:
            title_reservations.add(item.title_sha)
            reserved_bodies.add(item.body_sha)
            reserved_windows.update(sha(item.body[start:start + width]) for start in window_ranges(item.body, width))
        if prior_heading_floors is not None:
            need(parser.top_level_headings >= prior_heading_floors[source], 'historical heading census below published minimum')
        parser_receipts[source] = parser.counts()
    candidate = ArticleParser(streams['candidate'], lock['max_source_decoded_bytes_per_shard'], keep_last=False)
    groups = group_articles(list(candidate))
    parser_receipts['candidate'] = candidate.counts()
    eligible = []
    excluded_reservations = 0
    excluded_short_groups = 0
    for group in groups:
        if any(item.title_sha in title_reservations or item.body_sha in reserved_bodies for item in group):
            excluded_reservations += 1
            continue
        available = [item for item in group if len(item.body) >= width]
        if not available:
            excluded_short_groups += 1
            continue
        rep = min(available, key=lambda item: (item.title_sha, item.body_sha, item.raw_sha, item.ordinal))
        identifier = component_id(group)
        eligible.append((sha(domain + b'roster\0' + identifier), identifier, rep))
    eligible.sort()
    need(len(eligible) >= 2 * count + 1, 'independent source component floor failed')
    development = bytearray()
    placements = {'held': [], 'development': []}
    selected_eval = set()
    for role, members in (('held', eligible[:count]), ('development', eligible[count:2 * count])):
        for _, identifier, item in members:
            positions = window_ranges(item.body, width)
            draw = sha(domain + role.encode() + b'\0' + identifier)
            start = positions[int.from_bytes(draw, 'big') % len(positions)]
            window = item.body[start:start + width]
            window_sha = sha(window)
            need(window_sha not in selected_eval and window_sha not in reserved_windows, 'prespecified eval window overlaps prior or cross-role exact bytes')
            selected_eval.add(window_sha)
            placements[role].append({'component_sha256': identifier.hex(), 'article_ordinal': item.ordinal,
                                     'start_byte': start, 'window_sha256': window_sha.hex()})
            if role == 'development':
                development.extend(window)
    train = bytearray()
    train_seen = set()
    skipped_train_prior = 0
    skipped_train_eval = 0
    skipped_train_repeat = 0
    used_train_components = 0
    for _, _, item in eligible[2 * count:]:
        before = len(train_seen)
        for start in window_ranges(item.body, width):
            window = item.body[start:start + width]
            digest = sha(window)
            if digest in reserved_windows:
                skipped_train_prior += 1
            elif digest in selected_eval:
                skipped_train_eval += 1
            elif digest in train_seen:
                skipped_train_repeat += 1
            else:
                train_seen.add(digest)
                train.extend(window)
                if len(train_seen) == train_floor:
                    break
        used_train_components += int(len(train_seen) != before)
        if len(train_seen) == train_floor:
            break
    need(len(train_seen) == train_floor, 'independent training window floor failed')
    held_plan = canonical_json({'width': width, 'entries': placements['held']})
    receipt = {
        'status': 'qualified_source_only', 'study': lock['study'], 'parser': parser_receipts,
        'candidate_components': len(groups), 'candidate_components_removed_reservation': excluded_reservations,
        'candidate_components_removed_short': excluded_short_groups, 'candidate_components_eligible': len(eligible),
        'reserved_unique_title_digests': len(title_reservations), 'reserved_unique_body_digests': len(reserved_bodies),
        'reserved_unique_aligned_windows': len(reserved_windows), 'physical_window_bytes': width,
        'train_windows': len(train_seen), 'train_components_used': used_train_components,
        'development_components': count, 'held_components': count,
        'train_prior_windows_skipped': skipped_train_prior, 'train_eval_windows_skipped': skipped_train_eval,
        'train_duplicate_windows_skipped': skipped_train_repeat, 'exact_role_and_aligned_prior_window_overlap': 0,
        'train_window_bytes_sha256': sha(train).hex(), 'development_window_bytes_sha256': sha(development).hex(),
        'held_plan_sha256': sha(held_plan).hex(), 'held_text_written': False, 'model_outcomes_opened': 0,
    }
    return receipt, train, development, held_plan



FIT_SEEDS = (243071, 243079, 243093)


def fit_tape(seed, count, domain):
    # Hash rank, with an explicit index tiebreak; this is independent of NumPy/Torch RNG version.
    tag = domain.encode() + b'\0fit-order\0' + seed.to_bytes(8, 'little')
    indices = [i.to_bytes(4, 'little') for i in range(count)]
    indices.sort(key=lambda item: (sha(tag + item), item))
    return b''.join(indices)

def write_private(path, data):
    with open(path, 'xb', opener=lambda root, flags: os.open(root, flags, 0o600)) as stream:
        stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, default=Path(__file__).with_name('SOURCE_LOCK_E243.json'))
    for role in SOURCE_ROLES:
        parser.add_argument('--' + role.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--title-projection', type=Path, required=True)
    parser.add_argument('--title-projection-sha256', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    lock_bytes = args.lock.read_bytes()
    need(sha(lock_bytes).hex() == NATIVE_LOCK_SHA, 'native source plan changed')
    lock = duplicatesafe_json(lock_bytes)
    need(args.output_root.parent.is_dir() and not args.output_root.exists(), 'fresh private output root required')
    titles, registry_counts = projection_titles(args.title_projection, args.title_projection_sha256, lock)
    need(registry_counts == NATIVE_REGISTRY_COUNTS, 'opaque prior projection count disagrees with authenticated source receipt')
    files = {role: file_attest(getattr(args, role), lock['files'][role]) for role in SOURCE_ROLES}
    streams = {role: parquet_rows(getattr(args, role)) for role in SOURCE_ROLES}
    receipt, train, development, held_plan = qualify(streams, lock, titles, prior_heading_floors=NATIVE_PRIOR_HEADING_FLOORS)
    tapes = {seed: fit_tape(seed, receipt['train_windows'], lock['domain']) for seed in FIT_SEEDS}
    receipt['fit_index_tape_sha256'] = {str(seed): sha(tape).hex() for seed, tape in tapes.items()}
    receipt.update({'archives': files, 'source_lock_sha256': NATIVE_LOCK_SHA,
                    'title_projection_sha256': args.title_projection_sha256, 'title_projection_counts': registry_counts})
    with tempfile.TemporaryDirectory(dir=args.output_root.parent, prefix='.e243-qualify-') as temp:
        result = Path(temp, 'locked')
        result.mkdir(mode=0o700)
        result.joinpath(FIT_DIR).mkdir(mode=0o700)
        result.joinpath(HELD_DIR).mkdir(mode=0o700)
        write_private(result / FIT_DIR / 'train-windows.u8', train)
        write_private(result / FIT_DIR / 'development-windows.u8', development)
        for seed, tape in tapes.items():
            write_private(result / FIT_DIR / f'fit-order-{seed}.u32le', tape)
        write_private(result / HELD_DIR / 'plan.json', held_plan)
        write_private(result / 'qualification.json', canonical_json(receipt))
        need(not args.output_root.exists(), 'fresh private output root required')
        result.rename(args.output_root)
    print(canonical_json(receipt).decode(), end='')


if __name__ == '__main__':
    main()
