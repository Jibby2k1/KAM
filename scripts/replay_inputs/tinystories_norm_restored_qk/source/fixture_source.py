"""Independent generated story/window custody fixture against the archived LD02 selector."""
from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
import sys

from source_qualify import DELIM, complete, digest, fresh_role, record, replay_ld02, signature, touches, training_groups, write


def synthetic_story(seed,size=260):
    gen=Random(seed)
    return bytes(gen.randint(ord('a'),ord('z')) for _ in range(size))


def blob(keys):
    return DELIM+DELIM.join(synthetic_story(i) for i in keys)+DELIM


def test(args):
    cfg=json.loads(Path(__file__).with_name('SOURCE_TIMING_LOCK.json').read_bytes())
    src=args.ld02/'scripts'
    assert all(digest(src/path)==pin for path,pin in cfg['ld02_source_sha256'].items())
    sys.path.insert(0,str(src.resolve()))
    import audit_kam_tinystories_representation as legacy
    train=blob((1,2,88))
    shards={'validation':blob((1,3,4,5,6,7,100,102,103,104,105)),
            'test':blob((2,3,8,9,10,11,12,106,107,108,109))}
    prior={k:[list(complete(v))[1][0]+8] for k,v in shards.items()}
    reserved={signature(shards[k][a:a+129]) for k,starts in prior.items() for a in starts}
    ld02_settings={'validation':(229137,2),'test':(229141,2)}
    ours,forbidden,old_groups,old_windows=replay_ld02(train,shards,prior,reserved,ld02_settings)
    encountered=training_groups(train)
    for k,data in shards.items():
        encountered.update(record(data,a,b) for a,b in complete(data) if touches(prior[k],a,b))
    existing=(encountered,reserved.copy())
    for k,(seed,count) in ld02_settings.items():
        _,actual=legacy.select(train,shards[k],prior[k],existing,count=count,seed=seed)
        assert actual==ours[k]
    assert len(old_groups)==len(old_windows)==4
    seen=set(); windows=reserved|old_windows
    out={}
    for k,role in (('validation','development'),('test','held')):
        other='test' if k=='validation' else 'validation'
        across={record(shards[other],a,b) for a,b in complete(shards[other])}
        material,starts,receipt=fresh_role(train,shards[k],prior[k],forbidden,across,seen,windows,role,'fixture-salt',3)
        assert receipt['capacity_gate_met'] and len(starts)==3 and len(material)==3*129
        for at in starts:
            matches=[(a,b) for a,b in complete(shards[k]) if a<=at<at+129<=b]
            assert len(matches)==1
            a,b=matches[0]
            assert record(shards[k],a,b) not in forbidden|across and not touches(prior[k],a,b)
            assert shards[k][at:at+129] not in train
        out[role]=receipt['new_complete_stories_selected']
    assert len(seen)==6
    v=fresh_role(shards['test'],shards['test'],[],set(),set(),set(),set(),'held','fixture-fail',1)
    assert not v[2]['capacity_gate_met'] and not v[1] and not v[0]
    print(write(args.output,{'passed':True,'generated_only':True,'old_selector_commitments_exact_against_pinned_independent_implementation':True,
          'old_story_and_window_reservations':len(old_groups),'new_roles':out,'rejects_all_rows_repeated_in_fit_corpus':True,
          'native_corpus_or_evaluated_rows_loaded':False,'no_per_window_outputs':True}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--ld02',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    test(p.parse_args())
