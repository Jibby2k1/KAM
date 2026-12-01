"""Count statement collisions using already sealed private rows and sidecar."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def audit(work, out):
    receipt = load(work / 'aggregate.json')
    visible = work / 'reader-statement-only-private.json'
    labels = work / 'scorer-sidecar-private.json'
    assert sha(visible) == receipt['visible_reader_commitment'] and sha(labels) == receipt['private_scorer_sidecar_commitment']
    truth = {row['id']: row for row in load(labels)}
    readout = load(visible)
    assert set(truth) == {row['id'] for row in readout}
    result = Counter()
    for row in readout:
        options = row['candidates']
        slot = truth[row['id']]['exact_checked_witness_slot']
        control = [text for i, text in enumerate(options) if i != slot]
        result['query_equals_a_candidate'] += row['query'] in options
        result['candidate_collision'] += len(set(options)) != len(options)
        result['witness_equals_a_control'] += options[slot] in control
        result['control_equals_a_control'] += len(set(control)) != len(control)
    assert result['candidate_collision'] == receipt['same_bank_statement_collisions']
    output = {'protocol': receipt['protocol'], 'transport_aggregate_sha256': sha(work / 'aggregate.json'),
              'collision_counts': dict(result), 'candidate_unique_banks': len(readout)-result['candidate_collision'],
              'proof_ids_or_statement_rows_released':0, 'readers_scored':0}
    with out.open('x', encoding='utf-8') as handle:
        json.dump(output,handle,indent=2,sort_keys=True)
        handle.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    audit(args.work,args.out)
