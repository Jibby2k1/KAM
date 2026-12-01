"""Inspect committed SemEval reader geometry and score-side joins without printing rows."""
from argparse import ArgumentParser
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re

HERE = Path(__file__).parent
END = re.compile(r'\nWhich marked mention denotes (.+)\?\nA\. Span (One|Two)\nB\. Span (One|Two)\nAnswer with exactly A or B\.$')
MODES = ('literal','anonymized','identity_only')


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_receipt(receipt):
    lock = load(HERE/'execution-lock.json')
    assert receipt['execution_lock_sha256'] == sha(HERE/'execution-lock.json')
    assert receipt['code_and_protocol_sha256'] == lock['pre_materialization_sha256']
    assert all(sha(HERE/name) == digest for name,digest in receipt['code_and_protocol_sha256'].items())
    assert not receipt['models_scored'] and receipt['official_train_only'] and not receipt['official_test_members_opened']
    assert receipt['all_presentations_per_mode']==384 and receipt['total_modes']==list(MODES)
    assert sum(r['sources_repeating_an_exact_marked_nominal_outside_the_two_spans'] for r in receipt['families'].values()) == 5
    assert sum(r['opposite_direction_pairs'] for r in receipt['families'].values())==48


def verify_private(folder, receipt):
    for name, pin in receipt['commitments_to_private_inputs'].items():
        p=folder/name
        assert sha(p)==pin['sha256'] and p.stat().st_size==pin['bytes']
    prompts=load(folder/'blind'/'portable-prompts.json')
    truth=load(folder/'truth'/'portable-directions.json')
    roles=load(HERE/'role-glossary.json')
    assert set(prompts)==set(truth)==set(receipt['families'])
    for family, by_mode in prompts.items():
        glossary = next(v for rel,v in roles.items() if rel.lower()==family)
        role_names = glossary['role_names']
        assert set(by_mode)==set(MODES)
        labels=[json.loads(line) for line in (folder/'truth'/f'labels-{family}.jsonl').read_bytes().splitlines()]
        assert len(labels)==96
        for mode, pairs in by_mode.items():
            readers=[json.loads(line) for line in (folder/'blind'/f'reader-{mode}-{family}.jsonl').read_bytes().splitlines()]
            assert [r['id'] for r in readers]==[r['id'] for r in labels]
            assert len(pairs)==len(truth[family])==12
        for pair_idx, signs in enumerate(truth[family]):
            assert sorted(signs)==[-1,1]
            for source_idx, sign in enumerate(signs):
                source_rows = [by_mode[mode][pair_idx][source_idx] for mode in MODES]
                assert all(len(row)==4 for row in source_rows)
                completion=set()
                for row_idx, cells in enumerate(zip(*source_rows,strict=True)):
                    y=labels[(pair_idx*2+source_idx)*4+row_idx]
                    tails=[]
                    for field in cells:
                        suffix=END.search(field['prompt'])
                        assert suffix and set(field)=={'prompt','alignment'}
                        asked,option_a,option_b=suffix.groups()
                        assert {option_a,option_b}=={'One','Two'} and asked in role_names
                        before,_,_=field['prompt'].partition('\nSentence: ')
                        tails.append((before,field['prompt'].rpartition('\nRelation: ')[2]))
                        independent = (1 if asked==role_names[0] else -1) * (1 if option_a=='One' else -1)
                        assert independent==field['alignment'] and int(independent*sign<0)==y['gold_slot']
                        completion.add((asked,option_a))
                    assert len(set(tails))==1
                assert completion==set(itertools.product(role_names,('One','Two')))
    print('All private file digests, repeated roles and layouts, aligned signs, and invariant prompt framing verified.')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--receipt',type=Path,default=HERE/'reader-receipt.json')
    parser.add_argument('--panel',type=Path)
    args=parser.parse_args()
    receipt=load(args.receipt)
    verify_receipt(receipt)
    if args.panel:
        verify_private(args.panel,receipt)
    else:
        print('Count-only release scope and code commitments verified.')
