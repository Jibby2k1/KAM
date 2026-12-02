"""Generated answer-free join, inherited geometry, reserve and packet boundary fixtures."""
import re
from types import SimpleNamespace
from unittest.mock import patch

import label_free_json
from prepare_e267 import (HERE, LOCK_SHA, aligned, assign, candidate_bank, original_apis, pack,
                          review_exclusions, safe_json)


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        terms = list(re.finditer(r'\w+|[^\w\s]',text))
        return SimpleNamespace(ids=[r.group() for r in terms],offsets=[r.span() for r in terms])


def stops(f):
    try:
        f()
    except (ValueError,OSError):
        return
    raise AssertionError('expected a generated custody rejection')


def main():
    lock = safe_json(HERE/'SOURCE_LOCK_E267.json',LOCK_SHA)
    cfg = safe_json(HERE/'E252_LOCK.json',lock['e252_lock_sha256'])
    core, match = original_apis(lock)
    choices = (('A','night sky'),('B','winter lake'),('C','spring day'),('D','summer field'))
    native = {'id':'synthetic-a','question':{'stem':'Where do clouds gather?','choices':[{'label':l,'text':q} for l,q in choices]},
              'answerKey':{'NO-ANSWER-DECODE': ['}{\"',2,'x']},'extra':'the key "answerKey" is not a property here'}
    add = {**native,'fact1':'Clouds scatter blue rays.','answerKey':'NO-ANSWER-DECODE'}
    raw_decode = label_free_json.decode_value
    seen = []
    def tracked(raw):
        assert b'NO-ANSWER-DECODE' not in raw
        seen.append(raw)
        return raw_decode(raw)
    with patch.object(label_free_json,'decode_value',tracked):
        origins,facts=aligned(pack(native),pack(add),cfg['labels'],1,core.canon)
    assert len(seen)==5 and origins==[('synthetic-a',native['question']['stem'],choices,None)]
    assert facts == {'synthetic-a':add['fact1']}
    wrong={**add,'question':{**add['question'],'stem':'different'}}
    stops(lambda: aligned(pack(native),pack(wrong),cfg['labels'],1,core.canon))
    packet = ['Clouds store frozen ice.', 'Clouds contain tiny drops.', 'Clouds hold dense vapors.', 'Clouds block sun rays.']
    def encode(phases):
        return b''.join(pack({'number':i,'fact':fact,'answerish':'NO-ANSWER-DECODE'}) for i,fact in enumerate(phases,1))
    original=(packet[0],packet[2]); donors=(packet[1],packet[3])
    norm=lambda x: {core.canon(q) for q in x}
    with patch.object(label_free_json,'decode_value',tracked):
        reviewed, actual_origins, actual_donors = review_exclusions((encode(packet),encode(packet[::-1])),norm(original),2,core.canon)
    assert actual_origins == norm(original) and actual_donors==norm(donors) and len(reviewed)==4
    stops(lambda: review_exclusions((encode(packet),encode([*packet[:3],'faux notion'])),norm(original),2,core.canon))
    fresh=['Clouds reflect white flashes.','Clouds carry heavy droplets.']
    no_other_held='Clouds carry rare crystals.'
    ignored_duplicate='Clouds reflect dim lights.'
    words, pool=candidate_bank([*packet,*fresh,no_other_held,ignored_duplicate,ignored_duplicate],reviewed|norm([no_other_held]),core.canon,match.content)
    assert tuple(key for key,_,_ in pool) == tuple(core.canon(x) for x in fresh)
    other_choices = tuple((x,y) for x,y in choices)
    rows = [origins[0], ('synthetic-b','What changes when clouds grow?',other_choices,None),
            ('synthetic-c',native['question']['stem'],choices,None),
            ('synthetic-d','How are clouds made?',choices,None)]
    new_facts = {**facts,'synthetic-b':'Clouds modify blue hues.','synthetic-c':'Clouds relocate vast droplets.',
                 'synthetic-d':packet[1]}
    owner={r[0]:r[0] for r in rows}
    count, edges, selected, _ = assign(rows,new_facts,owner,{'synthetic-c'},reviewed,pool,cfg,Tokenizer(),lock,core,match)
    assert count['shared_development_archive_component_rows']==count['prior_review_clue_held_origin_rows']==1
    assert len(edges)==len(selected)==len({r[1][0] for r in selected})==2
    assert {donor for _,(donor,key) in selected}==norm(fresh)
    candidate_groups = dict(rows=[x for _,(_,x) in selected])
    assert len(candidate_groups['rows']) == 2
    result={'status':'pass','generated_only':True,'distinct_component_donor_assignments':2,'prior_reviewed_clue_classes_checked':2,
            'cross_role_collision_stops':2,'ignored_native_style_answer_values_decoded':0,'native_corpus_or_labels_opened':0}
    print(pack(result).decode(),end='')


if __name__ == '__main__':
    main()
