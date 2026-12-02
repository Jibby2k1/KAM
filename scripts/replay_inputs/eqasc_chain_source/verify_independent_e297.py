"""Independently recompute native pair totals and exact component closure."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

from audit_e297 import checked, canon, key, openbook_keys, sciq_keys


def flood(identities):
    memberships = defaultdict(set)
    for number, keys in enumerate(identities):
        for identity in keys:
            memberships[identity].add(number)
    remaining = set(range(len(identities)))
    groups = []
    while remaining:
        current = {min(remaining)}
        frontier = current.copy()
        seen_keys = set()
        while frontier:
            new_keys = set().union(*(identities[i] for i in frontier)) - seen_keys
            seen_keys.update(new_keys)
            frontier = set().union(*(memberships[k] for k in new_keys)) - current
            current.update(frontier)
        groups.append(current)
        remaining -= current
    return groups


def lexical(s):
    return s.split()


def distinct_valid_pairs(row, tokenize):
    q = row['question']['stem']
    answer = [choice for choice in row['question']['choices'] if choice['label'] == row['answerKey']][0]
    by_tag = defaultdict(set)
    labels_by_chain = defaultdict(set)
    for v in answer['chains']:
        facts = tuple(x['text'] for x in v[:2])
        tag = v[-1]['turk_label']['label']
        by_tag[tag].add(facts)
        labels_by_chain[tuple(map(canon, facts))].add(tag)

    forbidden = set(range(32)) | set(range(127, 160)) | {8232, 8233}

    def valid(facts):
        canonical = tuple(map(canon, facts))
        return (canonical[0] != canonical[1]
                and all(canon(t) and all(ord(c) not in forbidden for c in t) for t in [q, answer['text'], *facts])
                and not {'yes','no'} <= labels_by_chain[canonical])

    def sizes(facts):
        prefix = 'Question: {}\nCandidate answer: {}'.format(q, answer['text'])
        chunks = [f'\nFact {i}: {s}' for i,s in enumerate(facts,1)]
        tail = '\nDo the facts together provide a reasonable chain supporting the candidate answer?\nAnswer:'
        return [len(tokenize(prefix + ''.join(chunks[:n]) + (tail if n==2 and end else ''))) for n,end in [(0,False),(1,False),(2,False),(2,True)]]

    def contains(phrase, text):
        words = lexical(canon(text))
        wanted = lexical(canon(phrase))
        return any(words[start:start+len(wanted)] == wanted for start in range(len(words)))

    geometry=0
    width_ok=0
    pairs=[]
    for left, right in product(by_tag['yes'], by_tag['no']):
        if not valid(left) or not valid(right):
            continue
        equal_indexes = [j for j in (0, 1) if left[j] == right[j]]
        if len(equal_indexes) != 1 or sum(canon(x) == canon(y) for x,y in product(left,right)) != 1:
            continue
        geometry += 1
        if sizes(left) != sizes(right) or sizes(left[::-1]) != sizes(right[::-1]):
            continue
        width_ok += 1
        slot=equal_indexes[0]
        if contains(answer['text'], left[1-slot]) == contains(answer['text'], right[1-slot]):
            pairs.append((slot, set(left + right)))
    return geometry,width_ok,pairs


def main():
    p = ArgumentParser(description=__doc__)
    for name in ('dev','tokenizer','sciq','openbook','aggregate'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    checked(a.tokenizer,'tokenizer')
    import tokenizers
    assert tokenizers.__version__ == '0.22.2'
    tokenizer = tokenizers.Tokenizer.from_file(str(a.tokenizer))
    tokenize=lambda s: tokenizer.encode(s,add_special_tokens=False).ids
    rows=json.loads(checked(a.dev,'dev'))
    by_question=[{row['fact1'],row['fact2']} | {slot['text'] for choice in row['question']['choices'] for chain in choice['chains'] for slot in chain[:2]} for row in rows]

    def signatures(facts):
        return [{('qid',row['id']),('stem',canon(row['question']['stem']))} | {('fact',canon(x)) for x in item if canon(x)} for row,item in zip(rows,facts,strict=True)]

    broad=flood(signatures(by_question))
    detailed=[distinct_valid_pairs(row,tokenize) for row in rows]
    geometry,widths=(sum(info[i] for info in detailed) for i in (0,1))
    qualified=[entry[2] for entry in detailed]
    narrow_facts=[set().union(*(texts for _,texts in group)) for group in qualified]
    narrow=flood(signatures(narrow_facts))
    prior=[sciq_keys(a.sciq),openbook_keys(a.openbook)]

    def clean(members, facts):
        return not any(key(rows[i]['question']['stem']) in st or any(key(v) in tf for v in facts[i])
                       for i in members for st,tf in prior)

    clean_narrow=[group for group in narrow if any(qualified[i] for i in group) and clean(group,narrow_facts)]
    slot2=sum(any(slot==1 for i in group for slot,_ in qualified[i]) for group in clean_narrow)
    a1=json.loads(a.aggregate.read_bytes())
    primary=a1['panels']['strict']
    assert (len(broad),max(map(len,broad))) == (a1['full_candidate_graph']['components'],a1['full_candidate_graph']['max_component_questions'])
    assert geometry==a1['pair_filters']['strict_same_slot_one_shared_fact'] and widths==a1['pair_filters']['strict_same_width']
    assert sum(map(len,qualified))==primary['conservative_before_prior_exclusions']['pairs']
    assert len(clean_narrow)==primary['pair_only_after_prior_exclusions']['components']
    assert sum(len(qualified[i]) for group in clean_narrow for i in group)==primary['pair_only_after_prior_exclusions']['pairs']
    assert slot2==primary['pair_only_after_prior_exclusions']['slot_2_only_components']+primary['pair_only_after_prior_exclusions']['both_slots_components']
    assert sum(any(qualified[i] for i in group) and clean(group,by_question) for group in broad)==primary['conservative_after_prior_exclusions']['components']
    assert a1['primary_source_gate'] is False
    print(json.dumps({'status':'verified','independent_native_count_checks':9,'rows':len(rows)},sort_keys=True))


if __name__ == '__main__':
    main()
