"""Score two sealed role-blind training-source reviews, emitting only counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def pinned(path, expected=None):
    raw = path.read_bytes()
    signature = sha256(raw).hexdigest()
    if expected is not None:
        assert signature == expected
    return json.loads(raw), signature


def main(scope, output):
    prepared, prep_hash = pinned(scope / 'aggregate-receipt.json')
    plan, plan_hash = pinned(scope / 'plan.json', prepared['plan_sha256'])
    review = scope / 'private' / 'review'
    keeper = scope / 'private' / 'scorekeeper'
    ratings, rating_hash = {}, {}
    # Load and validate the complete blind votes before opening the map.
    for reader in ('one','two'):
        packet, _ = pinned(review / f'packet-{reader}.json',
                           prepared['role_blind_packet_sha256_by_reader'][reader])
        path = review / f'review-{reader}.json'
        assert path.stat().st_mode & 0o777 == 0o600
        tags, rating_hash[reader] = pinned(path)
        assert isinstance(tags, dict) and set(tags) == {item['code'] for item in packet['items']}
        assert len(tags) == 24 and set(tags.values()) <= set(plan['tags'])
        ratings[reader] = tags
    truths, _ = pinned(keeper / 'sealed-truth.json', prepared['scorekeeper_only_truth_sha256'])
    assert truths['plan_sha256'] == plan_hash
    assert truths['packet_sha256_by_reader'] == prepared['role_blind_packet_sha256_by_reader']
    mapped = defaultdict(dict)
    labels, owners = {}, {}
    for reader, tags in ratings.items():
        reference = truths['truth_by_reader'][reader]
        assert set(reference) == set(tags)
        for code, tag in tags.items():
            key = reference[code]
            unit_id, kind = key['family_code'], key['role']
            assert mapped[unit_id,kind].setdefault(reader, tag) == tag
            assert labels.setdefault((unit_id,kind), key['expected_tag']) == key['expected_tag']
            assert owners.setdefault(unit_id, key['publisher_direction']) == key['publisher_direction']
    assert len(owners) == 8 and len(mapped) == 24
    scalar = Counter()
    breakdown = {'overall': Counter(), 'Entailment': Counter(), 'Contradiction': Counter()}
    distribution = {'witness': Counter(), 'donor': Counter()}
    per_review_histograms = {name: Counter(tags.values()) for name, tags in ratings.items()}
    for group, label in owners.items():
        witness = mapped[group,'witness']
        witness_pass = all(tag == labels[group,'witness'] for tag in witness.values())
        donor_pass = []
        for role in ('donor-1','donor-2'):
            votes = mapped[group,role]
            assert len(votes) == 2 and labels[group,role] == 'irrelevant'
            donor_pass.append(all(tag == 'irrelevant' for tag in votes.values()))
            distribution['donor'].update(votes.values())
        distribution['witness'].update(witness.values())
        for stats in (breakdown['overall'], breakdown[label]):
            stats['families'] += 1
            stats['both_reviewers_witness_expected'] += witness_pass
            stats['both_reviewers_both_donors_irrelevant'] += all(donor_pass)
            stats['all_conditions_for_local_family'] += witness_pass and all(donor_pass)
            stats['donors'] += 2
            stats['donors_both_irrelevant'] += sum(donor_pass)
    for _, votes in mapped.items():
        assert set(votes) == {'one','two'}
        scalar['exact_agreement'] += votes['one'] == votes['two']
        scalar['items'] += 1
    assert scalar['items'] == 24 and breakdown['overall']['families'] == 8
    r = {'protocol':plan['protocol'] + '-blinded-local-screen', 'preparation_sha256': prep_hash,
         'plan_sha256': plan_hash,'reviewer_file_sha256':rating_hash,'source_only_publisher_train':True,
         'reader_provenance':'Two separately tasked blinded assessments by the same underlying assistant family.',
         'human_experts_or_context_review_used':False,'semantic_families':breakdown,
         'pooled_vote_usage_by_excerpt_role':distribution,'per_reviewer_tag_histograms':per_review_histograms,
         'inter_review_votes':scalar,'native_notmentioned_or_model_performance_scored':False}
    with output.open('x', encoding='utf-8') as file:
        json.dump(r, file, indent=2, sort_keys=True)
        file.write('\n')
    print(json.dumps({'summary':breakdown,'vote_agreement':scalar}, sort_keys=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scope', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.scope, args.output)
