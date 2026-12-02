"""Generated checks for original labels, echo shortcuts, context widths and grouping."""
import json
import re
from itertools import product

from audit_e311 import Case,answer_geometry,audit,extracted_gold,lanes,partition,projected_json,token_geometry


def tokenizer(text):
    rows=list(re.finditer(r'\w+|[^\w\s]',text))
    return [r[0] for r in rows],[r.span() for r in rows]


def check():
    q='Which vessel warms sooner?'; bkg='More heat raises temperature sooner.'
    altered='More heat raises temperature later.'
    left='Oak takes high heat; Pine takes low heat.'
    right='Oak takes low heat; Pine takes high heat.'
    a=Case('a',q,bkg,left,('Oak',)); b=Case('b',q,bkg,right,('Pine',))
    c=Case('c',q,altered,left,('Pine',))
    assert extracted_gold(a)==('Oak',('oak',))
    assert answer_geometry(a,b,('oak',),('pine',))
    assert answer_geometry(a,c,('oak',),('pine',))
    assert token_geometry(a,b,'situation',('Oak','Pine'),tokenizer)
    assert token_geometry(a,c,'background',('Oak','Pine'),tokenizer)
    shift=Case('d',q,bkg,'New Oak takes low heat; Pine takes high heat.',('Pine',))
    assert not answer_geometry(a,shift,('oak',),('pine',))
    assert not token_geometry(a,shift,'situation',('Oak','Pine'),tokenizer)
    repeated=Case('e',q,bkg,right+' Oak.',('Pine',))
    assert not answer_geometry(a,repeated,('oak',),('pine',))
    assert extracted_gold(Case('e',q,bkg,right,('Pine','Oak'))) is None
    echo=Case('e',q+' Oak is an option.',bkg,left,('Oak',))
    assert not answer_geometry(echo,echo,('oak',),('pine',))
    parts=lanes([a,b,c],tokenizer)
    assert parts['fixed_background'][0]['strict_shape']==[(0,1)]
    assert parts['fixed_situation'][0]['strict_shape']==[(0,2)]
    train=Case('old','Completely different query?',bkg,'different context',())
    group,role=partition([train,a,b,c],True)
    assert len(set(group))==len(role)==1
    gates=audit({'train':[train],'dev':[a,b,c]}, {},tokenizer)
    assert gates['graphs']['primary_question_and_context']['exact_clean_development_components']==0
    assert not any(gates['proposed_role_capacity_gate_by_lane'].values())
    blob=b'{"answers":[{"text":"omit me ] and \\\""}],"id":"answers","turk_label":{"label":"omit"},"correct_answer":"omit"}'
    wanted,k=projected_json(blob,{b'"answers"',b'"turk_label"',b'"correct_answer"'})
    assert wanted=={'answers':[],'id':'answers','turk_label':{},'correct_answer':''} and k==3
    # Any fixed prediction gets at most one of two opposite gold answers in either order.
    branches=0
    for options,guess in product([('Oak','Pine'),('Pine','Oak')],(0,1)):
        prediction=options[guess]
        assert sum(prediction==r.gold[0] for r in (a,b))==1
        branches+=1
    return {'fixture_checks_passed':True,'fixed_question_echo_cases':branches,'native_body_or_test_data_used':False}


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True))
