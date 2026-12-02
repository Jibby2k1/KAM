"""Independent source membership, frozen bank and lexical threshold audit for E219."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

ROOT=Path(__file__).resolve().parent
GEOM='47765065b6213d3607b2566f952c89613c80ff6f7ecd6d93eb9003485600c523'
OUT='d42b98627a9e5772c23942a1eefc06f1582b556234907c795c5b9c1851a20a59'
CALI='c18645bd1abaf0a2ec03dbb8f223843c8d4745a5150750361db39f6b555e211f'
SOURCES={'Job Titles.txt':'dccc15f010b96931a313d21a870e5b59f44be6cc93e954887c17f9beadbea79a',
         'Occupation Data.txt':'63e6029d3d30ff5c7cf39b5304a733b77a409e01c65ae7095fe92f6d18d74a66'}
VIEWS=('known_once','known_repeated','absent_once','absent_repeated','different_owner_once')


def raw(path,pin):
    blob=path.read_bytes()
    if sha256(blob).hexdigest()!=pin:
        raise ValueError('independent source or output commitment changed')
    return blob


def source_rows(path):
    lines=raw(path,SOURCES[path.name]).split(b'\n')
    return (tuple(p.decode('utf-8') for p in line.removesuffix(b'\r').split(b'\t'))
            for line in lines[1:] if line)


def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())


def proof(archives,roster):
    design=json.loads((ROOT/'design_e219.json').read_bytes())
    old=json.loads((ROOT/'design.json').read_bytes())
    geometry=json.loads(raw(roster/'geometry-lock.json',GEOM))
    summary=json.loads(raw(roster/'aggregate.json',OUT))
    cutoff=json.loads(raw(roster/'calibration-lock.json',CALI))
    legal={code:title for code,title,_ in source_rows(archives/'Occupation Data.txt')}
    membership=defaultdict(set)
    literal=defaultdict(set)
    for code,title,_,_ in source_rows(archives/'Job Titles.txt'):
        membership[normalize(title)].add(code)
        literal[code].add(title)
    assert len(legal)==1016 and summary['registered_pair_source_gate_passed'] and summary['typed_oracle_exact_views']==960
    roles=['calibration','held']
    observed={}
    rows_across={}
    def tokens(s):
        return re.findall(r'[^\W\d_]+',normalize(s))
    stop=set(old['contents_stop_words'])
    def content(s):
        return [w for w in tokens(s) if w not in stop]
    def shortlist(query,bank):
        names, scores=[],[]
        q=set(content(query))
        for code,title in bank:
            v=set(content(title))
            names.append(code)
            scores.append(Fraction(len(q.intersection(v)),max(1,len(q.union(v)))))
        return list(zip(names,scores,strict=True))

    for phase in roles:
        artifacts={}
        for label in ('reader','scorer'):
            fname=f'{phase}-{label}.jsonl'
            meta=geometry['phase_and_stream_pins'][fname]
            contents=raw(roster/fname,meta['sha256'])
            artifacts[label]=[json.loads(line) for line in contents.splitlines()]
            assert len(artifacts[label])==meta['row_count']
        source=artifacts['reader']
        gold={g['query_id']:g for g in artifacts['scorer']}
        assert len(source)==96 and len(gold)==480
        by_pair={}
        correct=0
        bank_rows=set()
        for episode in source:
            bank=episode['candidate_rows']
            assert len(bank)==len({c for c,t in bank})==8 and all(legal[c]==t for c,t in bank)
            visible={c for c,_ in bank}
            bank_rows.update(visible)
            assert len({c[:2] for c in visible})==1
            items={}
            for query in episode['queries']:
                expected=gold[query['query_id']]
                title,*rest=query['mentions']
                assert expected['pair_id']==episode['pair_id'] and all(title==x for x in rest)
                owner,=membership[normalize(title)]
                assert owner==expected['source_exact_owner'] and title in literal[owner]
                assert expected['exact_expected_visible_owner']==(owner if owner in visible else None)
                assert owner[:2]==expected['major_component']==next(iter(visible))[:2]
                bank_rows.add(owner)
                cells=shortlist(title,bank)
                max_score=max(v for _,v in cells)
                winning=[c for c,s in cells if s==max_score]
                tag=expected['view_role']
                assert len(query['mentions'])==(2 if tag.endswith('_repeated') else 1)
                items[tag]={'source':owner,'visible':owner in visible,'scores':cells,'top':max_score,
                            'winner':winning[0] if len(winning)==1 else None,'cue':title}
                correct+=1
            assert set(items)==set(VIEWS)
            assert items['known_once']==items['known_repeated'] and items['absent_once']==items['absent_repeated']
            assert items['known_once']['visible'] and not items['absent_once']['visible'] and items['different_owner_once']['visible']
            assert len({items[k]['source'] for k in ('known_once','absent_once','different_owner_once')})==3
            a,b=items['known_once'],items['absent_once']
            assert abs(len(content(a['cue']))-len(content(b['cue'])))<=1
            intervals=(0,Fraction(1,4),Fraction(1,2),1)
            assert next(i for i,v in enumerate(intervals) if a['top']<=v)==next(i for i,v in enumerate(intervals) if b['top']<=v)
            by_pair[episode['pair_id']]=items
        exact_hard=sum(any(c!=row['known_once']['source'] and v>0 for c,v in row['known_once']['scores']) and
                       row['absent_once']['top']>0 for row in by_pair.values())
        got=summary['source_capacity'][phase]
        assert exact_hard==got['selected_positive_lexical_hard_control_pairs'] and got['selected_pairs']==len(by_pair)
        assert len({c[:2] for c in bank_rows})==got['major_groups_selected']==11
        assert len({p['known_once']['source'] for p in by_pair.values()})==len({p['absent_once']['source'] for p in by_pair.values()})==96
        observed[phase]=(by_pair,correct,exact_hard)
        rows_across[phase]=bank_rows
    assert rows_across['calibration'].isdisjoint(rows_across['held'])
    assert {i[:2] for i in rows_across['calibration']}.isdisjoint(i[:2] for i in rows_across['held'])

    def evaluate(records,bar):
        buckets=Counter()
        for episode in records.values():
            outcome={}
            for tag,row in episode.items():
                guess=row['winner'] if row['top']>=bar else None
                answer=row['source'] if row['visible'] else None
                outcome[tag]=guess==answer
                buckets[tag]+=outcome[tag]
            buckets['joint_pairs']+=outcome['known_once'] and outcome['absent_once']
        return buckets

    sampled=[]
    for i in range(21):
        th=Fraction(i,20)
        grid=evaluate(observed['calibration'][0],th)
        sampled.append((grid['known_once']+grid['absent_once'],th))
    _,selected=max(sampled)
    assert str(selected)==cutoff['threshold']==summary['lexical_threshold']=='1'
    ret={}
    for phase in roles:
        chosen=evaluate(observed[phase][0],selected)
        official=summary[phase+'_lexical_diagnostic']
        assert chosen['known_once']==official['known_owner_correct'] and chosen['absent_once']==official['absent_correct_abstention']
        assert chosen['joint_pairs']==official['counts']['paired_single_mention_joint_correct']
        ret[phase]={'exact_publisher_oracle_checks':observed[phase][1],'positive_hard_lexical_pairs':observed[phase][2],
                    'known_owner_exact':chosen['known_once'],'absence_abstained':chosen['absent_once'],'both_correct_pairs':chosen['joint_pairs']}
    return {'exact_wires_sha256_verified':4,'threshold_independently_calibrated':str(selected),'held_rows_queried_by_model':0,
            'phase_overlap_exact_code_and_major_count':0,'both_role_results':ret,'raw_labels_or_cues_exported':0}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--archives',required=True,type=Path);p.add_argument('--roster',required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(proof(a.archives,a.roster),indent=2,sort_keys=True,allow_nan=False))
