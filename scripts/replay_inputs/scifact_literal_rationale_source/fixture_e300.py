"""Generated checks for source dependence and exact slot substitution."""
from itertools import combinations
import json
import re

from audit_e300 import audit, encode_view, eligible, exact_replacement, partition, source_partition, stance


def into_tokens(text):
    atoms=list(re.finditer(r'\w+|[^\w\s]', text))
    return [atom[0] for atom in atoms], [atom.span() for atom in atoms]


def into_tokens_with_terminal_newline(text):
    atoms=list(re.finditer(r'\w+|[^\w\s]\n?', text))
    return [atom[0] for atom in atoms], [atom.span() for atom in atoms]


def independent_groups(signatures):
    graph=[set() for _ in signatures]
    for i,j in combinations(range(len(signatures)),2):
        if signatures[i]&signatures[j]:
            graph[i].add(j)
            graph[j].add(i)
    todo=set(range(len(graph)))
    result=set()
    while todo:
        unseen={min(todo)}
        reached=set()
        while unseen:
            reached.update(unseen)
            unseen=set().union(*(graph[i] for i in unseen))-reached
        result.add(frozenset(reached))
        todo-=reached
    return result


def fixture():
    row={'id':0,'claim':'A constructed sentence','cited_doc_ids':[9],
         'evidence':{'9':[{'label':'SUPPORT','sentences':[0,2]}]}}
    doc={'doc_id':9,'title':'Made up','abstract':['north marker.', 'west marker.', 'blue marker.', 'east marker.', 'longer content here.']}
    assert stance(row,{9:doc})=='SUPPORT'
    pair,near,strict,swaps,trips=eligible(row,doc,[0,2],into_tokens)
    assert pair==near==strict=={0,2} and swaps==4 and trips==3
    original=encode_view(row,doc,3,{},into_tokens)
    witness=encode_view(row,doc,3,{0:doc['abstract'][3]},into_tokens)
    sham=encode_view(row,doc,3,{1:doc['abstract'][3]},into_tokens)
    assert exact_replacement(original,witness,0) and exact_replacement(original,sham,1)
    assert not exact_replacement(original,witness,1)
    donor='east marker.'
    assert doc['abstract'].count(donor)==1 and 3 not in original.spans
    changed=encode_view(row,doc,3,{0:'replacement has more words.'},into_tokens)
    assert not exact_replacement(original,changed,0)
    changed_offslot=encode_view(row,doc,3,{0:donor,1:'other sentence.'},into_tokens)
    assert not exact_replacement(original,changed_offslot,0)
    fused = encode_view(row, doc, 3, {}, into_tokens_with_terminal_newline)
    fused_after = encode_view(row, doc, 3, {0: donor}, into_tokens_with_terminal_newline)
    assert len(fused.spans)==4 and exact_replacement(fused, fused_after, 0)
    repeated={**doc,'abstract':['north marker.','west marker.','blue marker.','west marker.']}
    assert eligible(row,repeated,[0,2],into_tokens)[2]==set()
    chain=[{'one'},{'one','bridge'},{'bridge','two'},{'two'},{'other'},{'other'}]
    roots=partition(chain)
    got={frozenset(i for i,g in enumerate(roots) if g==root) for root in set(roots)}
    assert got==independent_groups(chain) == {frozenset({0,1,2,3}),frozenset({4,5})}
    old={**row,'id':25, 'claim':'Training unit', 'evidence':{}}
    newdoc={**doc,'doc_id':8,'title':'Different title'}
    new={**row,'id':26,'cited_doc_ids':[8],'evidence':{'8':[{'label':'SUPPORT','sentences':[0,2]}]}}
    groups,*_=source_partition({8:newdoc,9:doc},[old],[new])
    assert not groups['doc_and_exact_claim'][1]
    results=audit({8:newdoc,9:doc},[old],[new],into_tokens)
    assert results['claim_denominator']['doc_and_exact_claim']['train_clean']['claims']==0
    assert results['geometry_inputs']['strict_matched_donor_assignment_choices']==3
    assert results['primary_geometry_gate_passed'] is False
    return {'passed':True,'checks':15,'uses_generated_text_only':True}


if __name__=='__main__':
    print(json.dumps(fixture(),sort_keys=True))
