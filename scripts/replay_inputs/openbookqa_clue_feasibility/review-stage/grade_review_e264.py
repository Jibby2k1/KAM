"""Adjudicate two independently sealed blind clue reviews without exporting source rows."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


RECEIPT = '825b7a74ebb756f27cc76bc82fb4837c5c4d856da3df0db1ee3c616f198c4b35'
BOOLEANS = ('applicable', 'narrows', 'sufficient', 'natural')
CHOICES = frozenset(('A', 'B', 'C', 'D', '?'))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, 'wrong immutable review artifact')
    return [json.loads(line) for line in data.splitlines()]


def assessment(view, gold, record):
    if view == 'origin':
        return record['applicable'] and record['narrows'] and record['natural'] and record['choice'] == gold
    require(view == 'distractor', 'unknown source condition')
    return not record['narrows'] and not record['sufficient'] and record['natural'] and record['choice'] == '?'


def freeze_reviews(private_dir, pins):
    receipt, = rows(private_dir/'packet-receipt-safe.json', RECEIPT)
    require(receipt['groups'] == 48 and receipt['views_per_review'] == 96 and not receipt['held_roles_opened'],
            'wrong role packet size')
    outcome = {}
    for reviewer, pin in zip(('a', 'b'), pins, strict=True):
        commitment = receipt['reviewers'][reviewer]
        path = private_dir/f'judgments-{reviewer}.jsonl'
        require(path.is_file() and (path.stat().st_mode & 0o077) == 0, 'review file is not owner-only')
        judgment = rows(path, pin)
        expected = set(range(1, 97))
        require(len(judgment) == 96 and {r.get('number') for r in judgment} == expected
                and all(type(r['number']) is int and set(r) == {'number','choice',*BOOLEANS}
                        and all(type(r[k]) is bool for k in BOOLEANS) and r['choice'] in CHOICES for r in judgment),
                'incomplete or invalid structured judgments')
        outcome[reviewer] = ({row['number']: row for row in judgment}, commitment['sealed_mapping_sha256'])
    return outcome


def reduce_private(private_dir, reviews):
    by_pair = defaultdict(dict)
    for reviewer, (judgments, pin) in reviews.items():
        mapping = rows(private_dir/f'custody-map-{reviewer}.jsonl', pin)
        require(len(mapping) == 96 and {r['number'] for r in mapping} == set(judgments), 'review mapping changed')
        for row in mapping:
            cell = (reviewer, row['condition'])
            group = by_pair[row['pair']]
            require(cell not in group and row['gold'] in CHOICES-{'?'}, 'reused group/view or invalid gold')
            group[cell] = (row['gold'], judgments[row['number']])
    require(len(by_pair) == 48, 'wrong exact blind roster')
    keys = {(reviewer, view) for reviewer in ('a', 'b') for view in ('origin', 'distractor')}
    totals = Counter()
    for group in by_pair.values():
        require(set(group) == keys and len({gold for gold, _ in group.values()}) == 1, 'condition/custody drift')
        statuses = {key: assessment(key[1], gold, row) for key,(gold,row) in group.items()}
        for (reviewer, view), status in statuses.items():
            totals[f'{reviewer}_{view}_passed'] += status
        totals['both_origin_passed'] += statuses['a','origin'] and statuses['b','origin']
        totals['both_distractor_passed'] += statuses['a','distractor'] and statuses['b','distractor']
        totals['both_groups_passing_all_rules'] += all(statuses.values())
        for view in ('origin','distractor'):
            left, right = (group[reviewer,view][1] for reviewer in ('a','b'))
            totals[f'{view}_fact_supported_choice_agreement'] += left['choice'] == right['choice']
            totals[f'{view}_full_judgment_agreement'] += all(left[k] == right[k] for k in (*BOOLEANS, 'choice'))
    return dict(totals)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--private-review', required=True, type=Path)
    parser.add_argument('--a-pin', required=True)
    parser.add_argument('--b-pin', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    pins = (args.a_pin,args.b_pin)
    require(args.out.parent.is_dir() and (args.out.parent.stat().st_mode & 0o077) == 0, 'output handoff needs owner-only folder')
    stats = reduce_private(args.private_review, freeze_reviews(args.private_review, pins))
    result = {'study':'kam-e264-openbookqa-assigned-fact-dev-feasibility-v1', 'reviews_completed':2,
              'groups':48,'presentations_per_reviewer':96,'judgments_sha256':list(pins),
              'semantic_floor':24,'semantic_floor_passed':stats['both_groups_passing_all_rules']>=24,
              'counts':stats,'held_role_opened':False,'model_run_or_model_prompts_created':False}
    raw = json.dumps(result,sort_keys=True,separators=(',', ':')).encode() + b'\n'
    with args.out.open('xb') as handle:
        handle.write(raw)
    args.out.chmod(0o600)
    print(raw.decode(),end='')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError):
        raise SystemExit('E264 blind evidence grade stopped.') from None
