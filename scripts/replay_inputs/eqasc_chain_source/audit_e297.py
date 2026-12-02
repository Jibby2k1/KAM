"""Authenticate the eQASC development object and emit only aggregate geometry."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile


PINS = {
    'dev': ('515a34a92c4e69d54939d4b1c3c07fd17eb319d42b7cd0daf7fcfe81f372df8b', 46_000_000),
    'sciq': ('7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c', 3_000_000),
    'openbook': ('77f6e3877791aeef1c9ff28f55fd66c606f5431d0fdc70ba48d5aeee2b4e9fc1', 200_000),
    'tokenizer': ('c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78', 10_000_000),
    'protocol': ('d7223daa2270f237ef1b462f0e0501be32ec40f094b3109c47d7c86e7c0c42f7', 32_000),
}
WORD = re.compile(r'\w+')
CONTROLS = re.compile(r'[\x00-\x1f\x7f-\x9f\u2028\u2029]')
LABELS = {'yes', 'no', '?', 'fact1', 'fact2', 'fact12', 'bad-answer', 'not-quite', 'unsure'}


def require(test, issue):
    if not test:
        raise ValueError(issue)


def checked(path, kind):
    pin, cap = PINS[kind]
    require(0 < path.stat().st_size <= cap, f'{kind} size outside lock')
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, f'{kind} identity outside lock')
    return raw


@lru_cache(maxsize=262144)
def canon(text):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC', text).casefold()))


@lru_cache(maxsize=262144)
def key(text):
    return sha256(canon(text).encode()).hexdigest()


def text_ok(text):
    return bool(canon(text)) and CONTROLS.search(text) is None


def phrase_in(text, phrase):
    return f' {canon(phrase)} ' in f' {canon(text)} '


@dataclass(frozen=True)
class Question:
    qid: str
    stem: str
    answer: str
    all_facts: frozenset[str]
    chains: tuple


def parse(raw):
    rows = json.loads(raw)
    require(len(rows) == 926, 'unexpected development denominator')
    output = []
    all_chain_ids = set()
    labels = Counter()
    untagged = 0
    for row in rows:
        question = row['question']
        facts = {row['fact1'], row['fact2']}
        choices = question['choices']
        require(tuple(c['label'] for c in choices) == tuple('12345678'), 'invalid choice set')
        answers = [c for c in choices if c['label'] == row['answerKey']]
        require(len(answers) == 1 and row['answerKey'] == '1', 'unexpected correct-choice identity')
        candidates = []
        for choice in choices:
            for first, second, metadata in choice['chains']:
                a, b = first['text'], second['text']
                require(type(a) is str and type(b) is str, 'missing original chain facts')
                facts.update((a, b))
                chain_id = metadata['chain_id']
                require(type(chain_id) is str and bool(chain_id) and chain_id not in all_chain_ids,
                        'empty or duplicate retrieval identity')
                all_chain_ids.add(chain_id)
                if choice is not answers[0]:
                    require('turk_label' not in metadata, 'incorrect-answer chain unexpectedly rated')
                    untagged += 1
                    continue
                tag = metadata['turk_label']
                require(set(tag) == {'label'} and tag['label'] in LABELS, 'unexpected rated chain label')
                label = tag['label']
                labels[label] += 1
                candidates.append(((a, b), label))
        output.append(Question(row['id'], question['stem'], answers[0]['text'], frozenset(facts), tuple(candidates)))
    require(sum(labels.values()) == 9190 and len({q.qid for q in output}) == 926,
            'publisher rated-chain census or question identity mismatch')
    return output, dict(sorted(labels.items())), untagged


def partition(questions, facts=None):
    parents = list(range(len(questions)))
    first = {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, question in enumerate(questions):
        source = question.all_facts if facts is None else facts.get(i, ())
        identities = [('id', question.qid), ('stem', canon(question.stem))]
        identities.extend(('fact', canon(fact)) for fact in source)
        for identity in identities:
            if identity[1]:
                a, b = sorted((find(i), find(first.setdefault(identity, i))))
                parents[b] = a
    return [find(i) for i in range(len(questions))]


def shared_slot(left, right):
    left_keys = {canon(f) for f in left}
    right_keys = {canon(f) for f in right}
    if len(left_keys) != 2 or len(right_keys) != 2 or '' in left_keys | right_keys:
        return None
    if len(left_keys & right_keys) != 1:
        return None
    for slot in range(2):
        if left[slot] == right[slot]:
            return slot
    return None


def widths(question, chain, toklen):
    measures = []
    for facts in (chain, chain[::-1]):
        prefix = f'Question: {question.stem}\nCandidate answer: {question.answer}'
        first = f'{prefix}\nFact 1: {facts[0]}'
        second = f'{first}\nFact 2: {facts[1]}'
        entire = second + '\nDo the facts together provide a reasonable chain supporting the candidate answer?\nAnswer:'
        measures.extend(map(toklen, (prefix, first, second, entire)))
    return tuple(measures)


def candidates(questions, toklen):
    pairs = {'strict': [], 'release_sensitivity': []}
    counts = Counter()
    for i, question in enumerate(questions):
        if not all(map(text_ok, (question.stem, question.answer))):
            counts['excluded_question_or_answer_display'] += 1
            continue
        categories = {}
        for chain, label in question.chains:
            categories.setdefault(tuple(map(canon, chain)), set()).add(label)
        usable = {(chain, label) for chain, label in question.chains
                  if all(map(text_ok, chain)) and len(set(map(canon, chain))) == 2 and
                  not ({'yes', 'no'} <= categories[tuple(map(canon, chain))])}
        counts['excluded_conflicting_normalized_chain_groups'] += sum({'yes', 'no'} <= values for values in categories.values())
        positives = sorted(chain for chain, label in usable if label == 'yes')
        negatives = sorted({chain for chain, label in usable if label != 'yes'})
        negative_strict = {chain for chain, label in usable if label == 'no'}
        length_cache = {}
        for pos in positives:
            for neg in negatives:
                slot = shared_slot(pos, neg)
                if slot is None:
                    continue
                for name in ('strict', 'release_sensitivity'):
                    if name == 'strict' and neg not in negative_strict:
                        continue
                    counts[f'{name}_same_slot_one_shared_fact'] += 1
                    for chain in (pos, neg):
                        if chain not in length_cache:
                            length_cache[chain] = widths(question, chain, toklen)
                    if length_cache[pos] != length_cache[neg]:
                        continue
                    counts[f'{name}_same_width'] += 1
                    if phrase_in(pos[1-slot], question.answer) != phrase_in(neg[1-slot], question.answer):
                        counts[f'{name}_replaced_slot_answer_phrase_asymmetries'] += 1
                        if name == 'strict':
                            continue
                    pairs[name].append((i, slot, frozenset(pos + neg)))
    return pairs, counts


def evaluate_pairs(pairs, groups, excluded):
    grouped = {}
    admitted_rows = set()
    admitted_pair_counts_by_slot = Counter()
    for row, slot, _ in pairs:
        if groups[row] in excluded:
            continue
        grouped.setdefault(groups[row], set()).add(slot)
        admitted_rows.add(row)
        admitted_pair_counts_by_slot[slot] += 1
    first, second, both = (sum(x == case for x in grouped.values()) for case in ({0}, {1}, {0, 1}))
    # A both-slot component may fill exactly one stratum; each stratum requires at least six.
    underfill = max(0, 6-first) + max(0, 6-second)
    return {'pairs': sum(admitted_pair_counts_by_slot.values()), 'questions': len(admitted_rows),
            'components': len(grouped), 'slot_1_only_components': first, 'slot_2_only_components': second,
            'both_slots_components': both, 'slot_1_pairs': admitted_pair_counts_by_slot[0],
            'slot_2_pairs': admitted_pair_counts_by_slot[1], 'six_per_slot_simultaneously': underfill <= both}


def sciq_keys(path):
    checked(path, 'sciq')
    stems, facts = set(), set()
    with ZipFile(path) as archive:
        for name, count in (('train', 11679), ('valid', 1000), ('test', 1000)):
            member = f'SciQ dataset-2 3/{name}.json'
            require(0 < archive.getinfo(member).file_size < 15_000_000, 'unexpected prior SciQ source size')
            rows = json.loads(archive.read(member))
            require(len(rows) == count, 'unexpected prior SciQ role rows')
            for row in rows:
                stems.add(key(row['question']))
                passage = row['support']
                # Preserve whole passage and mechanically segmented sentences. This intentionally
                # does not infer renormalized fragments or claim to recover every word-boundary variant.
                facts.update(key(value) for value in [passage, *re.split(r'(?<=[.!?])\s+', passage)] if canon(value))
    return stems, facts


def openbook_keys(path):
    row = json.loads(checked(path, 'openbook'))
    require(row['scheme'] == 'nfkc-casefold-word-sequence-sha256-v1' and
            row['scope'] == 'E252 official dev/test plus all E264 reviewer clues' and
            row['no_native_answer_values_decoded'] is True, 'prior OpenBookQA source scope mismatch')
    return set(row['question_stem_sha256']), set(row['fact_sha256'])


def ancestry(questions, groups, keys, pair_facts=None):
    stems, facts = keys
    stem_hits = {i for i, q in enumerate(questions) if key(q.stem) in stems}
    fact_hits = {i for i, q in enumerate(questions)
                 if any(key(fact) in facts for fact in (q.all_facts if pair_facts is None else pair_facts.get(i, ())))}
    excluded = {groups[i] for i in stem_hits | fact_hits}
    return excluded, {'exact_stem_hit_questions': len(stem_hits), 'exact_fact_hit_questions': len(fact_hits),
                      'exact_union_hit_questions': len(stem_hits | fact_hits), 'excluded_components': len(excluded)}


def profile(questions, toklen, external):
    roles = partition(questions)
    group_sizes = Counter(roles)
    pairs, counts = candidates(questions, toklen)
    report = {'full_candidate_graph': {'components': len(group_sizes), 'max_component_questions': max(group_sizes.values())},
              'pair_filters': dict(sorted(counts.items())), 'ancestry': {}, 'panels': {}}
    excluded = set()
    for name, keys in external.items():
        hits, audit = ancestry(questions, roles, keys)
        report['ancestry'][name] = audit
        excluded |= hits
    for label, records in pairs.items():
        eligible_fact_rows = {}
        for i, _, facts in records:
            eligible_fact_rows.setdefault(i, set()).update(facts)
        narrow_groups = partition(questions, eligible_fact_rows)
        narrow_excluded = set()
        for keys in external.values():
            overlap, _ = ancestry(questions, narrow_groups, keys, eligible_fact_rows)
            narrow_excluded |= overlap
        report['panels'][label] = {
            'conservative_before_prior_exclusions': evaluate_pairs(records, roles, set()),
            'conservative_after_prior_exclusions': evaluate_pairs(records, roles, excluded),
            'pair_only_before_prior_exclusions': evaluate_pairs(records, narrow_groups, set()),
            'pair_only_after_prior_exclusions': evaluate_pairs(records, narrow_groups, narrow_excluded),
        }
    primary = report['panels']['strict']['conservative_after_prior_exclusions']
    report['primary_source_gate'] = primary['components'] >= 24 and primary['six_per_slot_simultaneously']
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for name in (*PINS, 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'output must be a fresh path')
    checked(args.protocol, 'protocol')
    checked(args.tokenizer, 'tokenizer')
    import tokenizers
    require(tokenizers.__version__ == '0.22.2', 'wrong tokenizer version')
    tokenizer = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    raw = checked(args.dev, 'dev')
    questions, labels, untagged = parse(raw)
    out = profile(questions, lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids),
                  {'SciQ': sciq_keys(args.sciq), 'OpenBookQA': openbook_keys(args.openbook)})
    out.update({'status': 'development_only_source_census', 'development_questions': len(questions),
                'author_rated': sum(labels.values()), 'author_released_detailed_labels': labels,
                'unrated_candidates_in_incorrect_choices': untagged, 'dev_bytes': len(raw),
                'registry_sha256': {kind: pins[0] for kind, pins in PINS.items()},
                'held_or_fit_source_opened': False, 'model_or_external_scorer_run': False,
                'strict_label_mapping': {'positive': 'yes', 'negative': 'no'},
                'broader_label_mapping': {'positive': 'yes', 'negative': 'all other released tags'},
                'conservative_source_graph_includes_unrated_other_answer_facts': True})
    with args.output.open('x') as dest:
        dest.write(json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
