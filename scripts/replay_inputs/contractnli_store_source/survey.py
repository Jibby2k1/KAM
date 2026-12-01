"""Screen ContractNLI's official training member for candidate evidence-swap geometry."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from tokenizers import Tokenizer


def digest(body):
    return sha256(body).hexdigest()


def words(text):
    return re.findall(r'[^\W\d_]+', text.casefold())


def canonical_url(url):
    parsed = urlsplit(url)
    return parsed.netloc.casefold().removeprefix('www.'), parsed.path.casefold().rstrip('/')


def grouping(docs):
    parent = list(range(len(docs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        parent[max(find(i), find(j))] = min(find(i), find(j))

    normalized = [words(d['text']) for d in docs]
    pins, urls = {}, {}
    for i, (doc, value) in enumerate(zip(docs, normalized, strict=True)):
        hash_key = digest(' '.join(value).encode())
        merge(i, pins.setdefault(hash_key, i))
        url_key = canonical_url(doc['url'])
        if all(url_key):
            merge(i, urls.setdefault(url_key, i))
    after_exact = len({find(i) for i in range(len(docs))})
    shingles = [{tuple(value[i:i + 5]) for i in range(len(value) - 4)} for value in normalized]
    matches = 0
    for i, a in enumerate(shingles):
        for j, b in enumerate(shingles[:i]):
            if min(len(a), len(b)) * 5 < max(len(a), len(b)) * 4:
                continue
            overlap = len(a & b)
            if 5 * overlap >= 4 * (len(a) + len(b) - overlap):
                merge(i, j)
                matches += 1
    return [find(i) for i in range(len(docs))], {'after_exact_text_and_url': after_exact, 'near_duplicate_edges': matches}


def assign_span(starts, stops, start, stop):
    left, right = bisect_right(stops, start), bisect_left(starts, stop)
    assert left < right
    return left, right


def independent_segments(ranges, length):
    chosen = 0
    prev_end = -1
    for left, right in sorted(ranges, key=lambda span: span[1]):
        if right - left == length and left >= prev_end:
            chosen += 1
            prev_end = right
    return chosen


def available_runs(length, excluded):
    merged = []
    for left, right in sorted(excluded):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    edges = [0, *(coordinate for pair in merged for coordinate in pair), length]
    return tuple(zip(edges[::2], edges[1::2], strict=True))


def inspect(corpus, codec, families):
    counts, statuses, formats = defaultdict(Counter), Counter(), Counter()
    supporting, stricter, native = defaultdict(set), defaultdict(set), set()
    witness_lengths, token_lengths = [], []
    for document, family in zip(corpus, families, strict=True):
        source = document['text']
        source_words = ' '.join(words(source))
        encoding = codec.encode(source, add_special_tokens=False)
        ids = encoding.ids
        starts, stops = list(zip(*encoding.offsets, strict=True))
        assert all(a <= b for a, b in zip(starts, starts[1:]))
        assert all(a <= b for a, b in zip(stops, stops[1:]))
        labels = document['annotation_sets'][0]['annotations']
        token_lengths.append(len(ids))
        formats[document['document_type']] += 1
        for data in labels.values():
            statuses[data['choice']] += 1
        if not 512 <= len(ids) <= 4096:
            continue
        span_map = [assign_span(starts, stops, left, right) for left, right in document['spans']]
        gold_ids = {i for label in labels.values() for i in label['spans']}
        protected = [span_map[i] for i in gold_ids]
        for label in labels.values():
            choice = label['choice']
            if choice == 'NotMentioned':
                assert not label['spans']
                native.add(family)
                continue
            counts[choice]['in_eligible_document'] += 1
            if len(set(label['spans'])) != 1:
                continue
            counts[choice]['single_source_span'] += 1
            span = label['spans'][0]
            lo, hi = span_map[span]
            witness_length = hi - lo
            if not 24 <= witness_length <= 192:
                continue
            counts[choice]['within_token_budget'] += 1
            a, b = document['spans'][span]
            sequence = ' '.join(words(source[a:b]))
            if not sequence or source_words.count(sequence) != 1:
                continue
            counts[choice]['unique_normalized_witness'] += 1
            forbidden = protected + [(max(0, lo - 32), min(len(ids), hi + 32))]
            runs = available_runs(len(ids), forbidden)
            free_donors = sum((right - left) // witness_length for left, right in runs)
            if free_donors < 2:
                continue
            counts[choice]['two_equal_token_windows_outside_any_evidence'] += 1
            witness_lengths.append(witness_length)
            supporting[choice].add(family)
            strict_candidates = [(left, right) for left, right in span_map
                                 if right - left == witness_length and any(
                                     a <= left and right <= b for a, b in runs)]
            if independent_segments(strict_candidates, witness_length) >= 2:
                counts[choice]['two_whole_annotated_unit_candidates'] += 1
                stricter[choice].add(family)
    return {'publisher_train_document_count': len(corpus), 'document_types': formats,
            'annotation_categories': statuses, 'by_label': counts,
            'token_counts_min_median_max': [min(token_lengths), sorted(token_lengths)[len(token_lengths)//2], max(token_lengths)],
            'witness_lengths_min_median_max': [min(witness_lengths), sorted(witness_lengths)[len(witness_lengths)//2], max(witness_lengths)] if witness_lengths else [],
            'family_capacity': {'sliding_window_any': len(set().union(*supporting.values())),
                                'sliding_window_by_label': {k: len(supporting[k]) for k in ('Entailment','Contradiction')},
                                'whole_source_span_any': len(set().union(*stricter.values())),
                                'whole_source_span_by_label': {k: len(stricter[k]) for k in ('Entailment','Contradiction')},
                                'native_notmentioned_geometry_groups': len(native)}}


def main(inputs, tokenizer, output):
    runner = Path(__file__).resolve()
    lock = json.loads(runner.with_name('lock.json').read_bytes())
    assert digest(runner.read_bytes()) == lock['source_code_sha256']
    assert digest(runner.with_name('protocol.json').read_bytes()) == lock['protocol_sha256']
    raw = inputs.read_bytes()
    assert digest(raw) == lock['train_member_sha256'] and digest(tokenizer.read_bytes()) == lock['tokenizer_sha256']
    corpus = json.loads(raw)['documents']
    assert len({doc['id'] for doc in corpus}) == len(corpus)
    families, lineage = grouping(corpus)
    tokenizer = Tokenizer.from_file(str(tokenizer))
    results = inspect(corpus, tokenizer, families)
    result = {'protocol': 'contractnli-matched-store-source-geometry-v1',
              'counts': results, 'template_family_coalescing': dict(lineage, families=len(set(families))),
              'fit_or_evaluate_models': False, 'donor_semantic_irrelevance_adjudicated': False,
              'scope': 'Publisher training source only. No test or development member data was accessed.',
              'lock_sha256': digest(runner.with_name('lock.json').read_bytes())}
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('inputs','tokenizer','output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.inputs, args.tokenizer, args.output)
