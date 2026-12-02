"""Adversarial global-occurrence and role-custody tests on generated source only."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json

from qualify_e249 import auth, qualify, HERE, LOCK_SHA
from qualify_e243 import canonical_json


def article(title, aligned_bytes):
    return f' = {title} = \n{aligned_bytes}\n'


def main():
    base = {'physical_train_window_bytes': 4, 'max_source_decoded_bytes_per_shard': 10000,
            'additional_public_preview_title_names': ['Viewer title']}
    original = auth(HERE / 'SOURCE_LOCK_E249.json', LOCK_SHA)
    policy = {**original, 'role_counts': {'training_windows': 10, 'development_articles': 2, 'held_articles': 2}}
    words = [[f'{i:02x}{j:02x}' for j in range(5)] for i in range(20, 35)]
    candidate = [('Old title', 'ABCDECHO'), ('Viewer title', 'VIEWECHO'), ('Possible candidate', 'ABCDFRESH123'),
                 ('Only bad windows', 'DUPEDUPE'), ('Other two bad words', 'ABCDECHO'),
                 ('Other fresh source', 'UNIQFR4S'), ('Short', 'x')]
    candidate += [(f'Other {i}', ''.join(row)) for i, row in enumerate(words)]
    joined = 'leading fragments outside articles\n' + ''.join(article(*x) for x in candidate) + article('Terminal', 'DUPETERM')
    streams = {'candidate': [joined], 'prior_train': [article('Old title', 'ABCDOLD1')],
               'prior_validation': [article('Old validation', 'VAL0')], 'prior_test': [article('Old test', 'TEST')]}
    receipt, payload = qualify(streams, base, policy, ())
    assert (receipt, payload) == qualify(streams, base, policy, ())
    assert payload and receipt['status'] == 'qualified_source_only'
    train, development, held_plan, tapes = payload
    census = receipt['global_occurrence_census']
    known = Counter(word[i:i + 4] for _, word in candidate for i in range(0, len(word) - 3, 4))
    assert census['candidate_complete_aligned_occurrences'] == sum(known.values())
    assert census['candidate_distinct_aligned_digests'] == len(known)
    assert census['candidate_occurrences_matching_aligned_prior'] == known['ABCD'] == 3
    assert census['candidate_occurrences_in_repeated_candidate_digests'] == sum(v for v in known.values() if v > 1) == 8
    assert census['candidate_occurrences_matching_both_exclusions'] == 3
    assert census['rejected_candidate_occurrences_union'] == 8
    assert receipt['component_removals'] == {'reserved_component': 2, 'representative_has_no_fresh_aligned_window': 1,
                                             'short_component': 1}
    cold = json.loads(held_plan)
    raw_held = []
    for row in cold['entries']:
        title, body = candidate[row['article_ordinal']]
        start = row['start_byte']
        exact = body.encode()[start:start + 4]
        assert sha256(exact).hexdigest() == row['window_sha256'] and len(title) > 0
        raw_held.append(exact)
    all_rows = [bytes(train[s:s + 4]) for s in range(0, len(train), 4)] + [bytes(development[s:s + 4]) for
                s in range(0, len(development), 4)] + raw_held
    assert len(all_rows) == len(set(all_rows)) == 14
    assert all(known[row.decode()] == 1 for row in all_rows)
    assert all(row not in {b'ABCD', b'ECHO', b'DUPE'} for row in all_rows)
    assert len({sha256(value).hexdigest() for value in tapes.values()}) == 3 and all(len(v) == 40 for v in tapes.values())
    assert receipt['held_text_written'] is False and census['reconstructed_E243_selected_cases'] == 0
    low = deepcopy(policy)
    low['role_counts']['held_articles'] = 50
    stop, result = qualify(streams, base, low, ())
    assert stop['status'] == 'fresh_article_component_capacity_stop' and result is None and stop['global_occurrence_census'] == census
    low['role_counts']['held_articles'] = 2
    low['role_counts']['training_windows'] = 9999
    stop, result = qualify(streams, base, low, ())
    assert stop['status'] == 'fresh_training_window_capacity_stop' and result is None and stop['global_occurrence_census'] == census
    fixture = {'status': 'pass', 'generated_only': True, 'distinct_role_windows': [10, 2, 2],
               'collision_union_occurrences_verified': 8, 'prior_and_repeated_intersection_verified': 3,
               'complete_roster_stops_verified': 2, 'exact_private_coordinate_roundtrip': 2,
               'fit_seed_tapes': len(tapes), 'old_data_or_outcomes_opened': 0}
    print(canonical_json(fixture).decode(), end='')


if __name__ == '__main__':
    main()
