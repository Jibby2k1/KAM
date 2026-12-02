"""Independently enumerate complete components and label-matched witnesses."""
from collections import Counter, defaultdict, deque
from hashlib import md5
from itertools import product
import json
import re
import unicodedata

import audit_e319 as study


def normalized(s):
    folded = unicodedata.normalize('NFKC',s).casefold()
    return tuple(re.findall(r'\w+',folded))


def transitive_components(rows, link_question):
    registry = {}
    edges = [set() for _ in rows]
    for index,r in enumerate(rows):
        items = [('topic',r.topic),('para',r.paragraph),('graph',r.graph),
                 ('context',tuple(normalized(x) for x in r.steps))]
        if link_question:
            items.extend((('qa',normalized(r.key)),('stem',normalized(r.stem))))
        for k in items:
            if k not in registry:
                registry[k] = index
            else:
                earlier = registry[k]
                edges[index].add(earlier)
                edges[earlier].add(index)
    groups = [-1] * len(rows)
    for initial in range(len(rows)):
        if groups[initial] >= 0:
            continue
        queue = deque([initial])
        groups[initial] = initial
        while queue:
            for nxt in edges[queue.popleft()]:
                if groups[nxt] < 0:
                    groups[nxt] = initial
                    queue.append(nxt)
    return tuple(groups)


def parse_literal(phrase):
    if not phrase.casefold().startswith('suppose ') or phrase.casefold().count('suppose ') != 1:
        return None
    parts = re.split(r' happens, how will it affect ', phrase[8:], flags=re.IGNORECASE)
    return tuple(parts) if len(parts) == 2 and all(normalized(x) for x in parts) else None


def cue_shape(cause):
    joined = unicodedata.normalize('NFKC',cause).casefold().replace('’',"'")
    lex = re.findall(r"(?:[^\W_]|(?<=[^\W_])'(?=[^\W_]))+", joined)
    cues = []
    others = []
    for word in lex:
        if word in study.CUES:
            cues.append(word)
        else:
            others.extend(normalized(word))
    return len(normalized(cause)), tuple(cues), tuple(others)


def apart(pair, signatures):
    shape, words, tail = signatures[pair[0].key]
    nshape, nwords, ntail = signatures[pair[1].key]
    if shape != nshape or words != nwords:
        return 2
    shares = set(tail).intersection(ntail)
    universe = set(tail).union(ntail)
    if tail == ntail or len(shares) < len(universe)/2:
        return 3
    return 4


def check_mode(rows, known, inventories, expected, path_range):
    groups_with_rows = {known[i] for i,r in enumerate(rows) if r.phase == 'dev'}
    train = {known[i] for i,r in enumerate(rows) if r.phase == 'train'}
    assert len(groups_with_rows) == expected['development_components']
    assert len(groups_with_rows.intersection(train)) == expected['development_components_touching_train']
    prior = set()
    for corpus, (given,_pin) in inventories.items():
        report = expected['source_overlap'][corpus]
        if given is None:
            assert not report['verified']
            continue
        stems, facts = given
        touches = set()
        counts = [0,0,0,0]
        for i, r in enumerate(rows):
            if r.phase != 'dev':
                continue
            step = [normalized(v) for v in r.steps]
            stamps = (study.label_free_key(r.stem) in stems,study.label_free_key(' '.join(r.steps)) in facts,
                      any(len(k)>=8 and study.label_free_key(' '.join(k)) in facts for k in step))
            for j,x in enumerate((*stamps,any(stamps))):
                counts[j] += int(x)
            if any(stamps):
                touches.add(known[i])
        assert [report.get(k,0) for k in ('stem','complete_paragraph','eight_word_original_step','union_rows')] == counts
        assert len(touches) == report['affected_components']
        prior.update(touches)
    clean = groups_with_rows - train - prior
    assert len(clean) == expected['would_leave_exact_clean_components']
    admissible = [(i,x) for i,x in enumerate(rows) if x.phase == 'dev' and known[i] in clean]
    assert len(admissible) == expected['would_leave_exact_clean_rows']
    assignment, _pins = study.blind_roles(rows,known,clean)
    idx = {x.key:i for i,x in enumerate(rows) if x.phase == 'dev'}
    dev = [x for x in rows if x.phase == 'dev']
    context = defaultdict(set)
    for r in dev:
        context[r.steps,normalized(r.stem)].add(r.winner)
    conflict = {r.key for r in dev if len(context[r.steps,normalized(r.stem)]) > 1}
    parsed = {r.key:parse_literal(r.stem) for r in dev}
    assert sum(v is None for v in parsed.values()) == expected['pair_census']['unparseable_stem_frames']
    assert len(conflict) == expected['pair_census']['exact_same_context_normalized_question_conflicting_label_rows']
    shape = {key:cue_shape(p[0]) for key,p in parsed.items() if p is not None}
    by_process = defaultdict(lambda: defaultdict(list))
    for r in dev:
        if r.key not in conflict:
            by_process[r.paragraph,r.graph,r.steps][r.winner].append(r)
    counts = defaultdict(Counter)
    winners = {}
    for bucket in by_process.values():
        for a,b in product(bucket['A'],bucket['B']):
            layer = 1
            a_frame,b_frame = parsed[a.key],parsed[b.key]
            if (a.options == b.options and a_frame and b_frame and a_frame[1] == b_frame[1] and
                a.source_type == b.source_type and a.source_type in ('in_paragraph','exogenous') and
                a.path_len == b.path_len and a.path_len in path_range and
                normalized(a.stem) != normalized(b.stem)):
                layer = apart((a,b),shape) if normalized(a_frame[0]) != normalized(b_frame[0]) else 2
            source = known[idx[a.key]]
            assert source == known[idx[b.key]]
            role = assignment.get(source)
            for k in study.LEVELS[:layer]:
                counts['all'][k] += 1
                if role:
                    counts[role][k] += 1
            if layer == 4 and role:
                order = study.safe_json_digest(study.PREFIXES[1], sorted([a.key,b.key]))
                record = (order,role,source,a.source_type,a.key,b.key)
                if a.graph not in winners or winners[a.graph][0] > order:
                    winners[a.graph] = record
    census = expected['pair_census']
    for key in study.LEVELS:
        assert counts['all'][key] == census['all_dev_tiers'][key]
        for phase in study.ROLES:
            assert counts[phase][key] == census['clean_tiers'][phase][key]
    assert len(winners)*2 == len({case for x in winners.values() for case in x[-2:]})
    value = study.safe_json_digest('kam-e319-witness-v1/',sorted(x[0] for x in winners.values()))
    assert value == census['selected_graph_commitment_sha256']
    for phase in study.ROLES:
        chosen = [x for x in winners.values() if x[1] == phase]
        v = census['matched_witness'][phase]
        assert len(chosen) == v['selected_pairs'] and len({x[2] for x in chosen}) == v['supported_independent_components']
        assert Counter(x[3] for x in chosen) == v['selected_pairs_by_type']
        assert len({x[2] for x in chosen if x[3] == 'in_paragraph'}) == v['in_paragraph_independent_components']
    return True


def generated_fixtures():
    normalize_examples = [
       ('suppose more alpha wire warms up happens, how will it affect Less lamps.', 'more alpha wire warms up', 'Less lamps.'),
       ('SUPPOSE there is no arc happens, how will it affect X.', 'there is no arc', 'X.'),
    ]
    for text,left,right in normalize_examples:
        assert parse_literal(text) == study.split_frame(text) == (left,right)
    assert parse_literal('suppose a, suppose b happens, how will it affect c') is None
    a = study.Row('dev','d1','p1','g1','t1',('same synthetic boilerplate foo.',), 'same complete question')
    b = study.Row('dev','d2','p2','g2','t2',('other boilerplate foo.',), 'same complete question')
    c = study.Row('train','t1','p2','g3','t2',('reserved invented step.',), 'different question')
    assert transitive_components([a,b,c],True) == (0,0,0)
    assert transitive_components([a,b,c],False) == (0,1,1)
    assert cue_shape("you didn’t add much wire")==study.fingerprints("you didn’t add much wire")[:3]
    assert cue_shape("more not alpha wire")!=cue_shape("not more alpha wire")


def main(args):
    generated_fixtures()
    expected = json.loads(args.output.read_bytes())
    rows, counts, inventories, _plan = study.load_base(args)
    assert counts == expected['publisher_role_counts']
    assert Counter(r.winner for r in rows if r.phase=='dev') == expected['publisher_development_gold_option_counts']
    primary = transitive_components(rows,True)
    context = transitive_components(rows,False)
    assert check_mode(rows,primary,inventories,expected['binding_scope_author_raw_path_length_1_to_3'], range(1,4))
    assert check_mode(rows,context,inventories,expected['descriptive_context_grouping_without_question_links'], range(1,4))
    assert check_mode(rows,primary,inventories,expected['descriptive_paper_1_to_3_edge_scope_raw_path_length_2_to_4'], range(2,5))
    train = (args.custody/'train_exclusion.private').read_bytes()
    candidates = []
    for size in range(1,23):
        width = size * (1<<20)
        if width < len(train) <= 2 * width:
            check = md5(md5(train[:width]).digest()+md5(train[width:]).digest()).hexdigest()+'-2'
            if check == '13a68163e6c4e237261838eedaf92b35-2':
                candidates.append(width)
    return {'passed':True,'generated_fixtures':True,'source_census_sha256':study.pin(args.output),
            'independent_connectivity_and_pair_enumeration_scopes':3,'independent_graph_witness_commitment_replayed':True,
            'publisher_train_multipart_etag_matching_tested_part_bytes':candidates,
            'publisher_test_question_bytes_opened':0,'model_scores_opened':False,'raw_text_or_id_output':False}


if __name__ == '__main__':
    print(json.dumps(main(study.arguments()),sort_keys=True,indent=2))
