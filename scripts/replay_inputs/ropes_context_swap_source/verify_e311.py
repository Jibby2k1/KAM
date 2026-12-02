"""Independent native pair, component, and ancestry check with local source custody."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

from audit_e311 import PINS,checked,previous_eqasc,previous_openbook,previous_sciq,read_archive,token_geometry


def normalized(text):
    return tuple(re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold()))


def components(rows):
    groups={}; memberships=defaultdict(set)
    for i,row in enumerate(rows):
        groups[i]=[{('qa',row.id)},*[{(k,normalized(getattr(row,k)))} for k in ('question','background','situation')]]
        groups[i]={x for part in groups[i] for x in part if x[1]}
        for key in groups[i]:
            memberships[key].add(i)
    unused=set(range(len(rows))); output={}
    while unused:
        seed=min(unused)
        reached={seed}; stack=[seed]; seen_keys=set()
        while stack:
            keys=groups[stack.pop()]-seen_keys
            seen_keys.update(keys)
            neighbors=set().union(*(memberships[k] for k in keys))-reached
            stack.extend(neighbors); reached.update(neighbors)
        for i in reached:
            output[i]=seed
        unused-=reached
    return output


def matches(source,phrase):
    text=normalized(source)
    idx=[]
    for i,token in enumerate(text):
        if token==phrase[0] and all(i+j<len(text) and text[i+j]==v for j,v in enumerate(phrase)):
            idx.append(i)
    return idx


def optical_eligible(left,right,first,second):
    signals=[]
    for row in [left,right]:
        store={i:matches(row.situation, words) for i,words in enumerate([first,second])}
        if any(len(v)!=1 for v in store.values()):
            return False
        indices=[store[i][0] for i in [0,1]]
        if set(range(indices[0],indices[0]+len(first)))&set(range(indices[1],indices[1]+len(second))):
            return False
        if any(matches(t,w) for t in [row.question,row.background] for w in [first,second]):
            return False
        signals.append(indices)
    return signals[0]==signals[1]


def native_verify(archive,out,sciq,openbook,eqasc):
    rows,_=read_archive(archive); a=json.loads(out.read_text())
    train,dev=rows['train'],rows['dev']; prefix=len(train)
    components_live=components(train+dev)
    legacy={components_live[i] for i in range(prefix)}
    background=set(); situation=set(); passes=0; rough_candidates=0
    for (i,r),(j,s) in combinations(enumerate(dev),2):
        if r.question!=s.question:
            continue
        eligible_b=r.background==s.background and normalized(r.situation)!=normalized(s.situation)
        eligible_s=r.situation==s.situation and normalized(r.background)!=normalized(s.background)
        rough_candidates+=eligible_b
        if not (eligible_b or eligible_s) or len(r.gold)!=1 or len(s.gold)!=1:
            continue
        one,two=normalized(r.gold[0]),normalized(s.gold[0])
        if not one or not two or one==two:
            continue
        (background if eligible_b else situation).add((i,j))
        passes+=optical_eligible(r,s,one,two)
    from hashlib import sha256
    def key(text):
        return sha256(' '.join(normalized(text)).encode()).hexdigest()
    touched=set()
    for corpus, keys in [('SciQ',previous_sciq(sciq)),('OpenBookQA',previous_openbook(openbook)),('eQASC',previous_eqasc(eqasc))]:
        stems,facts=keys; uri=stems|facts
        dependency=set()
        for i,r in enumerate(dev):
            if any(key(t) in uri for t in (r.question,r.background,r.situation)) or any(
                key(k) in facts for t in (r.background,r.situation) for k in re.split(r'(?<=[.!?])\s+',t) if len(normalized(k))>=8):
                dependency.add(i)
        assert len(dependency)==a['scoped_prior_exact_collisions'][corpus]['union_development_rows']
        touched.update(components_live[prefix+i] for i in dependency)
    counts=a['graphs']['primary_question_and_context'];d={components_live[prefix+i] for i in range(len(dev))}
    assert len(d)==counts['components_with_development_rows']
    assert len(d&legacy)==counts['development_components_touching_train']
    assert len(d-touched-legacy)==counts['exact_clean_development_components']
    assert sum(components_live[prefix+i] not in touched|legacy for i in range(len(dev)))==counts['exact_clean_development_rows']
    assert rough_candidates==counts['lanes']['fixed_background']['unfiltered_pair_topology']['same_question_fixed_field_different_variable_candidates']
    for label,pairs in [('fixed_background',background),('fixed_situation',situation)]:
        ledger=counts['lanes'][label]
        assert len(pairs)==ledger['all_development']['literal_opposite_gold']['qualifying_pairs']
        assert sum(all(components_live[prefix+r] not in touched|legacy for r in pair) for pair in pairs)==ledger['train_and_prior_clean']['literal_opposite_gold']['qualifying_pairs']
    assert passes==0 and not any(a['proposed_role_capacity_gate_by_lane'].values())
    return {'native_pair_and_group_check_passed':True,'native_dev_pair_combinations_checked':len(dev)*(len(dev)-1)//2}


def main():
    parser=ArgumentParser(description=__doc__)
    for key in ('archive','sciq','openbook','eqasc','aggregate','tokenizer'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    checked(args.tokenizer,'tokenizer')
    import tokenizers
    assert tokenizers.__version__=='0.22.2'
    from audit_e311 import Case
    toy=Case('a','Which vessel warms sooner?','Heat input raises warming rate.',
             'Oak takes high heat; Pine takes low heat.',('Oak',))
    counterpart=Case('b',toy.question,toy.background,
                     'Oak takes low heat; Pine takes high heat.',('Pine',))
    t=tokenizers.Tokenizer.from_file(str(args.tokenizer))
    def encode(text):
        out=t.encode(text,add_special_tokens=False)
        return (out.ids,out.offsets)
    assert token_geometry(toy,counterpart,'situation',('Oak','Pine'),encode)
    v=native_verify(args.archive,args.aggregate,args.sciq,args.openbook,args.eqasc)
    print(json.dumps({**v,'generated_real_tokenizer_fixture_passed':True},sort_keys=True))


if __name__=='__main__':
    main()
