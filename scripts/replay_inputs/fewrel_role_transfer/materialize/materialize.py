"""Build release-locked FewRel reader views with separately stored label metadata."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
PIN = 'fe2f9e3679d876bae099c7e29ba5af863ee7edbbe253ad51afc2fc31a33c06ba'
MARKERS = ('[FEWREL_MARK_A]', '[FEWREL_MARK_B]')
SOURCE_PINS = {
    'protocol.json': 'source_protocol_sha256',
    'audit.py': 'source_auditor_sha256',
    'aggregate.json': 'source_aggregate_sha256',
    'train_wiki.json': 'source_training_sha256',
    'pid2name.json': 'source_metadata_sha256',
}


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def key(*parts):
    return sha256('\0'.join(parts).encode('utf-8')).hexdigest()


def save(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
        f.write('\n')


def save_lines(path, rows):
    with path.open('x', encoding='utf-8') as f:
        for row in rows:
            json.dump(row, f, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
            f.write('\n')


def load_auditor(path):
    spec = importlib.util.spec_from_file_location('exact_source_auditor', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def rejoin_source(source, plan):
    for filename, field in SOURCE_PINS.items():
        assert pin(source / filename) == plan[field]
    audit = load_auditor(source / 'audit.py')
    audit.canaries()
    zoo = load(source / 'protocol.json')
    gold = load(source / 'aggregate.json')
    raw = load(source / 'train_wiki.json')
    relation = load(source / 'pid2name.json')
    assert gold['geometry_gate_passed'] and not gold['official_validation_or_test_used']
    assert gold['source_commit'] == plan['publisher_commit']
    pools, joined = {}, {}
    for family, props in zoo['fixed_roles'].items():
        for prop in props:
            assert prop not in pools
            pools[prop] = []
            for index, item in enumerate(raw.get(prop, ())):
                _, admitted = audit.check(item, prop, index)
                if admitted is not None:
                    pools[prop].append(admitted)
                    assert admitted.order_key not in joined
                    joined[admitted.order_key] = (family, prop, item)
    pairs, commitment = audit.greedily_balance(pools, equal_width=False)
    assert commitment == gold['private_selection_commitments']['primary'] == plan['full_source_primary_selection_commitment']
    assert sum(len(rows) for rows in pairs.values()) == gold['accepted_joint_pairs']
    for family, props in zoo['fixed_roles'].items():
        assert all(len(pairs[prop]) == gold['families'][family]['per_relation'][prop]['balanced_pairs'] for prop in props)
    return zoo, gold, pairs, joined, relation


def head_tail(row):
    return tuple((row[k][2][0][0], row[k][2][0][-1] + 1) for k in ('h', 't'))


def erase_entities(tokens, source_order_spans, fingerprint):
    assert all(mark not in tokens for mark in MARKERS)
    flip = int(key('fewrel-marker-v1', fingerprint)[-1], 16) & 1
    shuffled = MARKERS[flip:] + MARKERS[:flip]
    cut_tokens, projected = [], []
    previous = 0
    for span, marker in zip(source_order_spans, shuffled, strict=True):
        a, b = span
        assert 0 <= previous <= a < b <= len(tokens)
        cut_tokens.extend(tokens[previous:a])
        start = len(cut_tokens)
        projected.append((start, start + 1))
        cut_tokens.append(marker)
        previous = b
    cut_tokens.extend(tokens[previous:])
    reconstructed = []
    marker_to_literal = {marker: tokens[a:b] for marker, (a, b) in zip(shuffled, source_order_spans, strict=True)}
    for token in cut_tokens:
        reconstructed.extend(marker_to_literal.get(token, [token]))
    assert reconstructed == tokens
    assert all(cut_tokens[start:stop] in ([MARKERS[0]], [MARKERS[1]]) for start, stop in projected)
    return cut_tokens, projected


def generate_four(plan, row, family, prop, meta, pair_id, record):
    endpoint = head_tail(row)
    ordered = sorted(endpoint)
    head_first = endpoint[0] == ordered[0]
    assert head_first == (record.order == 0)
    assert ordered[0][1] <= ordered[1][0]
    label, gloss = meta[prop]
    assert all(isinstance(x, str) and x.strip() for x in (label, gloss))
    anon, anon_order = erase_entities(row['tokens'], ordered, record.fingerprint)
    source_id = key('fewrel-role-source-id-v1', record.order_key)
    result = {'literal': [], 'anonymized': [], 'labels': []}
    for asked in ('subject', 'object'):
        for reverse in (False, True):
            visible_id = key('fewrel-role-presentation-v1', source_id, asked, str(int(reverse)))
            order = (1, 0) if reverse else (0, 1)
            role_data = {'id': visible_id, 'asked_role': asked, 'relation_label': label, 'relation_gloss': gloss}
            for field, tokens, spans in [('literal', row['tokens'], ordered), ('anonymized', anon, anon_order)]:
                literal = {**role_data, 'tokens': tokens, 'candidate_spans': [list(spans[i]) for i in order]}
                assert set(literal) == set(plan['reader_fields'])
                assert all(0 <= a < b <= len(tokens) for a, b in literal['candidate_spans'])
                result[field].append(literal)
            head_slot = int(not head_first) ^ int(reverse)
            obj_slot = 1 - head_slot
            chosen = head_slot if asked == 'subject' else obj_slot
            verified_head = result['literal'][-1]['candidate_spans'][head_slot] == list(endpoint[0])
            verified_tail = result['literal'][-1]['candidate_spans'][obj_slot] == list(endpoint[1])
            assert verified_head and verified_tail
            hidden = {'id': visible_id, 'source_id': source_id, 'pair_id': pair_id, 'family': family,
                      'property_id': prop, 'head_first': head_first, 'layout_reversed': reverse, 'asked_role': asked,
                      'subject_slot': head_slot, 'object_slot': obj_slot, 'gold_slot': chosen}
            assert set(hidden) == set(plan['label_fields'])
            result['labels'].append(hidden)
    verify_group(result)
    return result


def verify_group(result):
    literal, anon, labels = (result[key_] for key_ in ('literal', 'anonymized', 'labels'))
    assert len(literal) == len(anon) == len(labels) == 4
    assert len(set(t['id'] for t in labels)) == 4
    assert len({t['source_id'] for t in labels}) == len({t['pair_id'] for t in labels}) == 1
    assert [t['id'] for t in literal] == [t['id'] for t in labels] == [t['id'] for t in anon]
    assert Counter(x['gold_slot'] for x in labels) == {0:2,1:2}
    assert [x['asked_role'] for x in labels] == ['subject','subject','object','object']
    assert [x['layout_reversed'] for x in labels] == [False,True,False,True]
    a,b,c,d = [t['gold_slot'] for t in labels]
    assert a == d and b == c and a != b
    for view in (literal, anon):
        x, y, z, w = view
        assert x['tokens'] == y['tokens'] == z['tokens'] == w['tokens']
        assert x['candidate_spans'] == z['candidate_spans'] == list(reversed(y['candidate_spans'])) == list(reversed(w['candidate_spans']))
    assert all(b-a == 1 for x in anon for a,b in x['candidate_spans'])


def generated(plan, audit):
    a = {'tokens':['fiction','inventor','began','new','company','.'],
         'h':['new company','Q11',[[3,4]]],'t':['inventor','Q22',[[1]]]}
    b = {'tokens':['studio','was','founded','by','some','person','.'],
         'h':['studio','Q33',[[0]]], 't':['some person','Q44',[[4,5]]]}
    counts = [0,0]
    for i,row in enumerate((a,b)):
        _, proof = audit.check(row,'P112',i)
        assert proof is not None
        d = generate_four(plan,row,'toy','P112',{'P112':['founded by','toy relation gloss']},'toy-pair',proof)
        assert d['literal'][0]['tokens'] == row['tokens']
        assert len(d['anonymized'][0]['tokens']) == len(row['tokens'])-1
        counts[proof.order] += 1
    assert counts == [1,1]
    return 8


def build(source, target):
    plan_path = HERE / 'protocol.json'
    assert pin(plan_path) == PIN
    plan = load(plan_path)
    zoo, source_count, pairs, raw, meta = rejoin_source(source, plan)
    fixtures = generated(plan, load_auditor(source / 'audit.py'))
    target.mkdir(mode=0o700)
    bins = {}
    ring = plan['primary_family_ring']
    membership = defaultdict(lambda: defaultdict(list))
    seen_keys = set()
    labels_seen = set()
    for family in [*ring, plan['sensitivity']['family']]:
        primary = family in ring
        group = 'primary' if primary else 'p22-sensitivity'
        destination = bins.setdefault(group, {'literal': [],'anonymized': [],'labels': []})
        props = list(zoo['fixed_roles'][family]) if primary else [plan['sensitivity']['single_property']]
        assert bool(source_count['families'][family]['qualifies']) == primary
        for prop in props:
            for first, second in pairs[prop]:
                assert (first.order, second.order) == (0,1)
                pair_id = key('fewrel-role-audited-pair-v1', first.order_key, second.order_key)
                membership[family]['pairs'].append(pair_id)
                for record in (first,second):
                    assert seen_keys.isdisjoint(record.keys)
                    seen_keys.update(record.keys)
                    audit_family, audit_prop, row = raw[record.order_key]
                    assert (audit_family,audit_prop) == (family,prop)
                    data = generate_four(plan,row,family,prop,meta,pair_id,record)
                    for name, rows in data.items():
                        destination[name].extend(rows)
                    membership[family]['sources'].append(data['labels'][0]['source_id'])
                    membership[family]['properties'].append(prop)
                    for x in data['labels']:
                        assert x['id'] not in labels_seen
                        labels_seen.add(x['id'])
                        membership[family]['presentations'].append(x['id'])
    family_count = {}
    for family, rows in membership.items():
        family_count[family] = {'pairs':len(rows['pairs']), 'source_rows':len(rows['sources']),
                                'presentations_per_variant':len(rows['presentations']),
                                'property_ids':sorted(set(rows['properties'])),
                                'pair_order_commitment':key('pair-commitment',*rows['pairs']),
                                'source_order_commitment':key('source-commitment', *rows['sources']),
                                'presentation_order_commitment':key('presentation-commitment', *rows['presentations'])}
        assert family_count[family]['pairs'] == source_count['families'][family]['balanced_pairs']
        assert family_count[family]['source_rows'] == 2*family_count[family]['pairs']
        assert family_count[family]['presentations_per_variant'] == 4*family_count[family]['source_rows']
    primary_props = [set(family_count[family]['property_ids']) for family in ring]
    assert len(set.union(*primary_props)) == sum(map(len, primary_props))
    cycles = []
    for i, family in enumerate(ring):
        phase = dict(zip(('fit','development','test'), (ring[(i+j)%3] for j in range(3)), strict=True))
        assert phase['fit'] == family and len(set(phase.values())) == 3
        cycles.append({'id':'fit-'+family, **phase, 'counts_by_phase':{k:family_count[f]['presentations_per_variant'] for k,f in phase.items()}})
    artifacts = {}
    for group, dataset in bins.items():
        directory = target / group
        directory.mkdir(mode=0o700)
        for mode, named in [('literal','reader-literal.jsonl'),('anonymized','reader-anonymized.jsonl'),('labels','labels.jsonl')]:
            path = directory / named
            save_lines(path, dataset[mode])
            artifacts[f'{group}/{named}'] = {'sha256':pin(path),'rows':len(dataset[mode]),'bytes':path.stat().st_size}
        assert len({t['id'] for t in dataset['labels']}) == len(dataset['labels'])
        for recs in zip(dataset['literal'],dataset['anonymized'],dataset['labels'],strict=True):
            assert len({t['id'] for t in recs}) == 1
        family_indices = defaultdict(list)
        for index, row in enumerate(dataset['labels']):
            family_indices[row['family']].append(index)
        for family, indices in family_indices.items():
            assert len(indices) == family_count[family]['presentations_per_variant']
            for mode, name in [('literal','reader-literal'),('anonymized','reader-anonymized'),('labels','labels')]:
                named = f'{name}-{family}.jsonl'
                path = directory / named
                save_lines(path, (dataset[mode][index] for index in indices))
                artifacts[f'{group}/{named}'] = {'sha256':pin(path),'rows':len(indices),'bytes':path.stat().st_size}
    sources_total = sum(d['source_rows'] for d in family_count.values())
    assert len(seen_keys) == 3 * sources_total
    manifest = {
        'protocol':plan['protocol'],'protocol_sha256':PIN, 'publisher_commit':plan['publisher_commit'],
        'full_source_primary_selection_commitment':plan['full_source_primary_selection_commitment'],
        'family_roster':family_count,'primary_cycles':cycles,'p22_used_in_primary_cycles':False,
        'data_fields':{'reader':plan['reader_fields'],'labels':plan['label_fields']},
        'artifact_commitments':artifacts, 'private_production_aggregate':True,
        'source_disjointness_checked':{'source_rows':sources_total,'unique_entity_codes':2*sources_total,
                                      'unique_normalized_fingerprints':sources_total,'across_primary_and_p22':True},
        'generated_fixture_presentations_per_view':fixtures, 'presentations_per_source_per_view':4,
        'official_development_or_test_opened':False,'scorers_run':0,
        'materializer_sha256':pin(Path(__file__)), 'source_aggregate_sha256':plan['source_aggregate_sha256'],
    }
    save(target / 'split-manifest.json',manifest)
    print('Materialized and verified sealed FewRel views; source manifests and labels remain private.')


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for arg in ('source','work'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.work.resolve())
