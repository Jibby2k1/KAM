"""Train-member-only SemEval-2010 Task 8 source qualification."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import unicodedata
import zipfile

import networkx as nx

ARCHIVE_SHA = '3bfd3ed634d844c9f95d1e4a1bb042b1c6d498ed7b4182dcadecde9bb95a8e71'
ARCHIVE_BYTES = 1964087
ARCHIVE_REF = '3ed01ed5cec6731f631b83f3ab5cd3c8532f7e68'
SCOUT_SHA = '7073647e39c7c223f4ec5421466fa64f74ac5c1cadb11009d32df1492ac42ed7'
PREFIX = 'SemEval2010_task8_all_data/SemEval2010_task8_training/'
SCOUT_RELATIONS = ('Cause-Effect', 'Instrument-Agency', 'Component-Whole', 'Message-Topic')
RELATIONS = {*SCOUT_RELATIONS, 'Product-Producer', 'Content-Container', 'Entity-Origin', 'Entity-Destination', 'Member-Collection'}
SALT = b'kam-semeval-native-role-2010-v1\0'
WORD = re.compile(r'\w+')
ROW = re.compile(r'(\d+)\t"(.*)"')
LAB = re.compile(r'([A-Za-z-]+)\((e1,e2|e2,e1)\)')
TAGS = re.compile(r'(.*?)<e1>([^<>]+)</e1>(.*?)<e2>([^<>]+)</e2>(.*)')
PLACE = '\0'
A, B = 'e1,e2', 'e2,e1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wire(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


def words(value):
    return tuple(WORD.findall(unicodedata.normalize('NFKC', value).casefold()))


@dataclass(frozen=True)
class Record:
    id: int
    relation: str
    direction: str
    endpoints: tuple
    full: tuple
    masked: tuple
    bin: tuple
    exact_offsets: tuple


def decode(raw):
    # Original train content uses one annotated record per four lines.
    lines = raw.decode('utf-8-sig').splitlines()
    if len(lines) != 32000:
        raise ValueError(f'Unexpected train line count {len(lines)}')
    parsed, labels = [], Counter()
    for step in range(0, 32000, 4):
        line, label, comment, empty = lines[step:step + 4]
        match = ROW.fullmatch(line)
        if match is None or int(match[1]) != 1 + step // 4 or not comment.startswith('Comment:') or empty.strip():
            raise ValueError(f'Train row framing at row index {1 + step // 4}')
        idx, sentence = int(match[1]), match[2]
        span = TAGS.fullmatch(sentence)
        if span is None or sum(sentence.count(t) for t in ('<e1>', '</e1>', '<e2>', '</e2>')) != 4:
            raise ValueError(f'Invalid exactly-once tagged spans at row index {idx}')
        pre, first, between, second, post = span.groups()
        clean = ''.join(span.groups())
        start_a = len(pre)
        end_a = start_a + len(first)
        start_b = end_a + len(between)
        end_b = start_b + len(second)
        if clean[start_a:end_a] != first or clean[start_b:end_b] != second or not (start_a < end_a <= start_b < end_b):
            raise ValueError(f'Unexpected offsets at row index {idx}')
        if label == 'Other':
            labels['Other'] += 1
            continue
        typed = LAB.fullmatch(label)
        if typed is None or typed[1] not in RELATIONS:
            raise ValueError(f'Train label grammar at row index {idx}')
        rel, order = typed.groups()
        labels[rel] += 1
        if idx > 7109 or rel not in SCOUT_RELATIONS:
            continue
        sides = (words(first), words(second))
        if not all(sides):
            raise ValueError(f'Empty normalized marked nominal at row index {idx}')
        distance = len(words(between))
        band = (0 if distance <= 2 else 1 if distance <= 7 else 2)
        bins = (*sorted(min(len(side), 2) for side in sides), band)
        masked = (*words(pre), PLACE, *words(between), PLACE, *words(post))
        parsed.append(Record(idx, rel, order, sides, words(clean), masked, bins, ((start_a, end_a),(start_b,end_b))))
    if sum(labels.values()) != 8000:
        raise ValueError('Incorrect train ID census')
    return parsed, labels


class Components:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        i, j = self.find(a), self.find(b)
        if i == j:
            return
        if (self.size[i], -i) < (self.size[j], -j):
            i, j = j, i
        self.parent[j] = i
        self.size[i] += self.size[j]


def occurrences(tokens):
    grams = Counter(zip(tokens, tokens[1:]))
    return {(g, k) for g, n in grams.items() for k in range(n)}


def qualifies(x, y):
    # Occurrence sets turn each multiset intersection into an ordinary intersection.
    return min(len(x),len(y)) >= 4 and 19 * len(x & y) >= 9 * (len(x) + len(y))


def similar_pairs(rows):
    inventories = [occurrences(row) for row in rows]
    frequencies = Counter(itertools.chain.from_iterable(inventories))
    prefix_map = defaultdict(list)
    for current, inventory in enumerate(inventories):
        if len(inventory) < 4:
            continue
        # A match cannot leave more than floor(length/10) items unmatched on either side.
        # Its first common item in the shared order therefore appears in both prefixes.
        prefix = sorted(inventory, key=lambda gram: (frequencies[gram], gram))[:len(inventory)//10 + 1]
        candidates = set(itertools.chain.from_iterable(prefix_map[gram] for gram in prefix))
        for other in sorted(candidates):
            a, b = sorted((len(inventory), len(inventories[other])))
            if 10*a < 9*b:
                continue
            if qualifies(inventory, inventories[other]):
                yield other, current
        for gram in prefix:
            prefix_map[gram].append(current)


def form_components(records):
    comp = Components(len(records))
    joins = Counter()
    for name, keys in [('endpoint', lambda row: row.endpoints), ('full', lambda row: (row.full,)), ('masked', lambda row: (row.masked,))]:
        prior = {}
        for i, row in enumerate(records):
            for k in set(keys(row)):
                if k in prior:
                    comp.join(prior[k], i)
                    joins[name] += 1
                else:
                    prior[k] = i
    for i, j in similar_pairs([row.masked for row in records]):
        comp.join(i, j)
        joins['masked_near'] += 1
    result = defaultdict(list)
    for index, row in enumerate(records):
        result[comp.find(index)].append(row)
    return {min(row.id for row in group): group for group in result.values()}, joins


def row_preference(a, b):
    return sha(SALT + wire(sorted((a, b))))


def pair_relation(pure, family):
    rows_by_stratum = defaultdict(lambda: defaultdict(list))
    for component, rows in pure.items():
        for row in rows:
            if row.relation == family:
                rows_by_stratum[row.bin][row.direction].append((component, row.id))
    choices = {}
    for strata in rows_by_stratum.values():
        for (a, id_a), (b, id_b) in itertools.product(strata[A], strata[B]):
            if a == b:
                continue
            edge = tuple(sorted((a,b)))
            item = (row_preference(id_a, id_b), id_a, id_b)
            if edge not in choices or item < choices[edge]:
                choices[edge] = item
    graph = nx.Graph()
    graph.add_nodes_from(sorted(component for component, rows in pure.items() if rows[0].relation == family))
    for rank, (edge, item) in enumerate(sorted(choices.items(), key=lambda pair: pair[1]), 1):
        graph.add_edge(*edge, weight=-rank)
    pairing = nx.max_weight_matching(graph, maxcardinality=True)
    stable = sorted((choices[tuple(sorted(edge))], edge) for edge in pairing)
    admitted = stable[:12] if len(stable) >= 12 else []
    assert len({c for _, edge in stable for c in edge}) == 2*len(stable)
    always = Counter(row.direction for group in pure.values() for row in group if row.relation == family)
    orientations = Counter(tuple(sorted({row.direction for row in group})) for group in pure.values() if group[0].relation == family)
    metric = {'pure_components': graph.number_of_nodes(), 'pure_rows_by_direction': dict(always),
              'A_only_components': orientations[A,], 'B_only_components': orientations[B,], 'both_directions_components': orientations[A,B],
              'components_in_a_matchable_edge': sum(deg > 0 for _,deg in graph.degree), 'component_matching_edges': len(choices),
              'maximum_disjoint_matched_pairs': len(stable), 'frozen_pairs': len(admitted)}
    return metric, [(item[1], item[2]) for item,_ in admitted]


def zip_read(archive):
    content = archive.read_bytes()
    if (len(content),sha(content)) != (ARCHIVE_BYTES, ARCHIVE_SHA):
        raise ValueError('Public archive byte pin mismatch')
    def named_bundle_member(bundle, member, limit):
        exact = [entry for entry in bundle.infolist() if entry.filename == PREFIX + member]
        if len(exact) != 1 or not 0 < exact[0].file_size <= limit:
            raise ValueError('Invalid bounded unique member metadata')
        with bundle.open(exact[0]) as f:
            contents = f.read(limit + 1)
        if len(contents) != exact[0].file_size:
            raise ValueError('Unexpected member size after read')
        return contents
    with zipfile.ZipFile(archive) as bundle:
        readme = named_bundle_member(bundle, 'README.txt', 10000)
        terms = readme.decode('utf-8-sig').lower()
        if not all(mark in terms for mark in ('iris hendrickx', 'preslav nakov', 'creative commons', '3.0 unported', 'creativecommons.org/licenses/by/3.0', 'version 1.0: march 5, 2010')):
            raise ValueError('Train member lacks published version and license provenance')
        train = named_bundle_member(bundle, 'TRAIN_FILE.TXT', 2_000_000)
    return train, readme


def check_witness(pairs_by_family, records, components):
    by_id = {row.id: row for row in records}
    group_of = {row.id: component for component, rows in components.items() for row in rows}
    known = []
    for family, pairs in pairs_by_family.items():
        for a,b in pairs:
            left,right = by_id[a],by_id[b]
            if (left.relation,right.relation,left.direction,right.direction) != (family,family,A,B) or left.bin != right.bin:
                raise AssertionError('Witness has wrong family, direction, or geometry')
            known.extend((left,right))
    if len(known) != len({group_of[row.id] for row in known}):
        raise AssertionError('Witness repeats a grouped source component')
    for a,b in itertools.combinations(known,2):
        if set(a.endpoints) & set(b.endpoints) or a.full == b.full or a.masked == b.masked or qualifies(occurrences(a.masked), occurrences(b.masked)):
            raise AssertionError('Direct comparison found overlap in witness')
    return sha(wire(pairs_by_family))


def audit(path, out):
    train, readme = zip_read(path)
    records, all_train = decode(train)
    components, joins = form_components(records)
    pure = {i: group for i,group in components.items() if len({row.relation for row in group}) == 1}
    cross = {i: group for i,group in components.items() if i not in pure}
    report, choices = {}, {}
    for family in SCOUT_RELATIONS:
        report[family], choices[family] = pair_relation(pure, family)
        report[family]['admitted_original_rows_by_direction'] = dict(Counter(row.direction for row in records if row.relation == family))
        report[family]['excluded_cross_family_rows'] = sum(row.relation == family for group in cross.values() for row in group)
    sealed = check_witness(choices, records, components)
    passing = [name for name in SCOUT_RELATIONS if report[name]['frozen_pairs'] == 12]
    result = {'scout_sha256': SCOUT_SHA, 'source': {'archive_revision': ARCHIVE_REF, 'archive_sha256': ARCHIVE_SHA, 'archive_bytes': ARCHIVE_BYTES,
              'train_member': PREFIX+'TRAIN_FILE.TXT', 'train_sha256': sha(train), 'train_bytes': len(train),
              'notice_member': PREFIX+'README.txt', 'notice_sha256': sha(readme), 'notice_version': '1.0 2010-03-05', 'license': 'CC-BY-3.0',
              'official_test_member_opened': False, 'train_ids_verified': 8000, 'verified_two_ordered_character_spans': 8000,
              'editorial_historical_tail_excluded': 891, 'original_train_id_ceiling': 7109, 'all_train_label_counts': dict(all_train),
              'document_ids_in_train_schema': False},
          'candidate_original_source_rows': len(records), 'one_thread_source_only': True, 'group_join_counts': dict(joins),
          'coalesced_components': len(components), 'largest_component_rows': max(map(len,components.values())),
          'mixed_family_components_excluded': len(cross), 'rows_excluded_for_mixed_families': sum(map(len,cross.values())),
          'families': report, 'fixed_gate_families': list(SCOUT_RELATIONS), 'families_meeting_12_pairs': passing,
          'all_families_qualified': passing == list(SCOUT_RELATIONS), 'private_selection_commitment_sha256': sealed,
          'scanner_sha256': sha(Path(__file__).read_bytes()), 'networkx': nx.__version__, 'scored_any_model': False}
    with out.open('x', encoding='utf-8') as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write('\n')
    print('Count-only capacity receipt SHA-256',sha(out.read_bytes()))


def fixture():
    rng = random.Random(182006)
    mini = [tuple(rng.choices('abcde', k=n)) for n in [*range(4,40)] * 4]
    # Exact matches, shared repetitive bigrams and one-position edits give true positives.
    mini += [tuple('abcde' * 4),tuple('abcded' + 'abcde' * 3),tuple('abcde' * 4),tuple('a' * 20),tuple('a' * 21)]
    data = [occurrences(row) for row in mini]
    expected = {(i,j) for i,j in itertools.combinations(range(len(mini)),2) if qualifies(data[i],data[j])}
    assert set(similar_pairs(mini)) == expected
    family = SCOUT_RELATIONS[0]
    def sample(i,d,b):
        return Record(i,family,d,((str(i),),(str(i+1),)),(str(i),),(str(i),),b,((0,1),(2,3)))
    group = {0:[sample(1,A,(1,1,0))], 1:[sample(2,B,(1,1,0)),sample(3,A,(1,1,1))],
             2:[sample(4,B,(1,1,1))],3:[sample(5,A,(1,1,1))]}
    measure, _ = pair_relation(group,family)
    assert measure['maximum_disjoint_matched_pairs'] == 2 and measure['frozen_pairs'] == 0
    print('Exact multiset prefix and mixed-orientation component matching fixtures passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.fixture:
        fixture()
    else:
        audit(args.archive, args.out)
