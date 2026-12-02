"""Independent generated offset, exact Jaccard, ZIP-directory and treatment checks."""
from argparse import ArgumentParser
from collections import Counter
from email.message import Message
from itertools import combinations
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from source_geometry import article_shingles, annotated_template, benchmark_groups, crossed_panels, exact_query_targets, prefix_edges
from source_transport import file_digest, header_matches, intake


HERE=Path(__file__).resolve().parent


def reject(run):
    try:
        run()
    except ValueError:
        return
    raise AssertionError('An invalid generated input passed a gate')


def geometry(spec):
    source='Zoë arrived, and Zoë later glanced up.'
    target='Zoë'
    second=source.rindex(target)
    raw={'passage':{'text':source,'entities':[{'start':0,'end':2},{'start':second,'end':second+2}]}}
    qa={'query':'@placeholder arrived before dusk.', 'answers':[{'start':0,'end':2,'text':target}]}
    a,b,c=exact_query_targets(raw,qa)
    assert a==[(0,3,target)] and b==[(0,3,target),(second,second+3,target)] and c==[target]
    reject(lambda:exact_query_targets(raw,{**qa,'answers':[{'start':0,'end':3,'text':target}]}))
    reject(lambda:exact_query_targets(raw,{**qa,'query':'Zoë saw @placeholder.'}))
    one=annotated_template('@placeholder inherited from Marie Curie.', ['Marie Curie','Curie'])
    two=annotated_template('@placeholder inherited from Ada Lovelace.', ['Ada Lovelace'])
    assert one==two

    frame=list(range(spec['active_source_tokens']))
    answer=(5_500,5_501)
    radius=spec['context_radius_predeclared'][0]
    witness=tuple(range(1_000,1_008))+answer+tuple(range(1_011,1_019))
    sham=tuple(range(2_000,2_008))+answer+tuple(range(2_011,2_019))
    carrier=tuple(range(3_000,3_018))
    rows=crossed_panels(frame,witness,sham,carrier,answer,radius,spec)
    for typ in ('witness','sham','noop'):
        assert Counter(rows[typ,'far'])==Counter(rows[typ,'near'])
    for p in ('far','near'):
        off=spec[p+'_slot_offset']
        actual={i for i,(x,y) in enumerate(zip(rows['witness',p],rows['sham',p])) if x!=y}
        assert actual==set(range(off,off+len(witness)))-{off+radius,off+radius+1}
    assert rows['noop','far']==rows['noop','near']
    reject(lambda:crossed_panels(frame,witness,sham[1:]+(20_000,),carrier,answer,radius,spec))
    bad=frame[:]; bad[:2]=answer
    reject(lambda:crossed_panels(bad,witness,sham,carrier,answer,radius,spec))


def graphs(roster):
    p=random.Random(238168)
    for ratio in (roster['article_jaccard_threshold'],roster['query_entity_template_jaccard_threshold']):
        n,d=ratio
        for _ in range(48):
            data={str(i):frozenset(p.sample(list(range(17)),k=p.randrange(17))) for i in range(40)}
            brute=set()
            for x,y in combinations(sorted(data),2):
                a,b=data[x],data[y]
                if a and b and len(a&b)*d>=len(a|b)*n:
                    brute.add((x,y))
            assert set(prefix_edges(data,n,d))==brute
    stories={'a':article_shingles('a b c d e f g h i j k l'),
             'b':article_shingles('a b c d e f g h i j k m'),
             'c':article_shingles('The quick red rabbit jumped across the snow.'),
             'd':article_shingles('Blazing above the great falls a single rescue light shone.')}
    qs={'b/q':frozenset('hero touched silver cup after match'.split()),
        'c/q':frozenset('hero touched silver cup after match'.split()),
        'd/q':frozenset('other relation'.split())}
    role=benchmark_groups(stories,{'b/q':'b','c/q':'c','d/q':'d'},qs,roster)
    assert sorted(g for sets in role.values() for g in sets)==[['a','b','c'],['d']]
    assert role==benchmark_groups(dict(reversed(list(stories.items()))),{'b/q':'b','c/q':'c','d/q':'d'},qs,roster)
    same=benchmark_groups(stories,{'b/q':'b','c/q':'c','d/q':'d'},qs,roster,query_exact={'b/q':'repeat','d/q':'repeat'})
    assert [g for sets in same.values() for g in sets]==[['a','b','c','d']]


def transport(spec):
    h=Message()
    for key,value in {'Content-Type':'application/zip','Content-Length':str(spec['bytes']),
                      'ETag':f'"{spec["etag"]}"','x-amz-version-id':spec['s3_version']}.items():
        h[key]=value
    header_matches(h,spec)
    h.replace_header('Content-Length','13')
    reject(lambda:header_matches(h,spec))
    with TemporaryDirectory() as d:
        a=Path(d)/'record-fixture.zip'
        write_entries=[spec['allowed_native_member'],*spec['physically_unopened_members']]
        with ZipFile(a,'w') as z:
            for k in write_entries:
                z.writestr(k,b'only generated fixture')
        generated={**spec,'bytes':a.stat().st_size,'sha256':file_digest(a)}
        receipt=intake(a,generated)
        assert receipt['training_body_opened'] is False and receipt['official_dev_and_test_bodies_opened'] is False
        reject(lambda:intake(a,{**generated,'sha256':'0'*64}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('receipt',type=Path)
    a=p.parse_args()
    lock=json.loads((HERE/'SOURCE_LOCK.json').read_bytes())
    geometry(lock['render']); graphs(lock['roster']); transport(lock['archive'])
    report={'generated_only':True,'passed':True,'unicode_inclusive_author_offsets':True,
            'fixed_answer_tokens_occurrence_geometry_and_counterpart_noop':True,
            'indexed_exact_jaccard_equals_bruteforce_on_96_panels':True,
            'transitive_cross_feature_components_and_deterministic_roles':True,
            'transport_header_zip_directory_and_digest_checks':True,
            'native_dataset_transport_or_decode_done':False}
    with a.receipt.open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
