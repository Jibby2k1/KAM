"""Rejoin the frozen NHC source witness and produce separate blind/grade files."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import dataclass
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

from bs4 import BeautifulSoup
import oracle as independent

HERE=Path(__file__).resolve().parent
PROTOCOL_SHA='a5cc9663e57c74ee224695d893d64cad88fe5d7fc52e383da43b67090517682f'
SOURCE_SHA='e3721fd45b3de2f355fd15d1560fb39f7bc824cd9747eec6f52909ad4d7dc1f5'
SOURCE_LOCK='b9526bc985d1e8f4074ed0a1d1be1ca705ccbce197e921786b2d464cca2a7424'
WITNESS='106644316df0d966c25de63da182017a888506fe8d361c2f02b3a4603bc72cb0'
CONDS=('before','after')
QUESTION=('support','wind_value')
SEAL_FIELDS={'PROTOCOL.md':PROTOCOL_SHA}
TITLE=re.compile(r'\bFORECAST/ADVISORY NUMBER \d+\Z')
VALID=re.compile(r'^FORECAST VALID (\d{2})/(\d{4})Z(?= |\.{3}|$)')
ISSUE=re.compile(r'^\d{4} UTC [A-Z]{3} [A-Z]{3} \d{1,2} \d{4}$')
WIND=re.compile(r'^MAX WIND (\d{1,3}) KT(?:\.| |$)')
HOUR=timedelta(hours=1)
MINUTE=timedelta(minutes=1)


def sha(value):
    return sha256(value).hexdigest()


def wire(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()


def load(path,expected=None):
    raw=path.read_bytes()
    if expected is not None and sha(raw)!=expected:
        raise ValueError('A pinned source or input has changed')
    return json.loads(raw)


def verify_path(path,expected):
    if sha(path.read_bytes())!=expected:
        raise ValueError('Exact source or software pin mismatch')


def persist(path,value):
    raw=wire(value)
    with path.open('xb') as file:
        file.write(raw)
    return {'sha256':sha(raw),'bytes':len(raw)}


def ident(*parts):
    return sha(wire(['kam-nhc-frozen-issued-reader-v1',*parts]))


def clock(value):
    return value.strftime('%Y-%m-%dT%H:%MZ')


def norm(line):
    return ' '.join(line.upper().strip().split())


@dataclass(frozen=True)
class Bulletin:
    body_pin:str
    atcf:str
    issue:datetime
    valid:datetime
    wind:int
    header:str
    forecast:str

    @property
    def document(self):
        return 'D'+ident('doc-hash',self.body_pin)[:8].upper()

    def text(self):
        return f'Bulletin {self.document}\n{self.header}\nForecast excerpt\n{self.forecast}'


def excerpt(raw,check,stamp):
    # Recover exact decoded spans from publisher text without whitespace normalization.
    dom=BeautifulSoup(raw,'html.parser')
    body=[pre.get_text('',strip=False) for pre in dom.find_all('pre') if 'FORECAST/ADVISORY NUMBER' in pre.get_text('',strip=False)]
    if len(body)!=1:
        raise ValueError('Exact official advisory preformatted body is unavailable')
    rows=body[0].splitlines(keepends=True)
    labels=[norm(row) for row in rows]
    num,atcf,issue,valid,wind=check[1],check[0],check[2],check[3],check[4]
    title=[i for i,t in enumerate(labels) if TITLE.search(t) and int(t.split()[-1])==num]
    head=[i for i,t in enumerate(labels) if t.startswith('NWS ') and t.endswith(' '+atcf) and t.split()[-1]==atcf]
    date_lines=[i for i,t in enumerate(labels) if ISSUE.fullmatch(t)]
    if not(len(title)==len(head)==len(date_lines)==1 and title[0]<head[0]<date_lines[0]):
        raise ValueError('Exact original header boundaries are ambiguous')
    candidates=[]
    for i,line in enumerate(labels):
        m=VALID.match(line)
        if m and (m[1],m[2])==(valid.strftime('%d'),valid.strftime('%H%M')):
            candidates.append(i)
    if len(candidates)!=1:
        raise ValueError('Cannot isolate unique original target-valid line')
    start=candidates[0]
    end=next((i for i,x in enumerate(labels[start+1:],start+1) if x.startswith(('FORECAST VALID','OUTLOOK VALID'))),len(rows))
    numbers=[(j,m) for j in range(start+1,end) if (m:=WIND.match(labels[j]))]
    if len(numbers)!=1 or int(numbers[0][1][1])!=wind or date_lines[0]>=start:
        raise ValueError('Exact source wind or cutoff frame differs')
    end=numbers[0][0]
    header=''.join(rows[title[0]:date_lines[0]+1]).rstrip('\r\n')
    forecast=''.join(rows[start:end+1]).rstrip('\r\n')
    if header not in body[0] or forecast not in body[0] or any(x in header+forecast for x in ('\nQuestion\n','\nForecast excerpt\n','\nBulletin D')):
        raise ValueError('Verbatim source excerpts or delimiters failed')
    return Bulletin(stamp,atcf,issue,valid,wind,header,forecast)


def rejoin(src,available):
    source=load(src/'aggregate.json',SOURCE_SHA)
    plan=load(src/'advisory-plan.json',source['advisory_plan_sha256'])
    lock=load(src/'execution-lock.json',SOURCE_LOCK)
    for field,file in (('transport_sha256','fetch.py'),('metadata_sha256','metadata.py'),('outcome_parser_sha256','qualification.py'),
                       ('prior_parser_sha256','prior_parser.py'),('expanded_parser_sha256','expanded_parser.py')):
        verify_path(src/file,lock[field])
    got=load(available/'advisory-fetch.json',source['advisory_capture_sha256'])
    if len(got['responses'])!=276 or source['control_and_target_witness_sha256']!=WITNESS or not source['full_source_admission'] or source['reserve_fit_gate_if_training']:
        raise ValueError('Exact source qualification/fit reserve commitments differ')
    sys.path.insert(0,str(src.resolve()))
    import qualification as q
    if Path(q.__file__).resolve()!=src.resolve()/'qualification.py':
        raise ValueError('Wrong qualification module binding')
    extracted,_=q.dialect.source_events(available,plan,got)
    groups=q.dialect.components(extracted,True)
    by_block=defaultdict(set)
    for i,event in enumerate(extracted):
        by_block[groups[i]].add(event['block'])
    if any(len(blocks)>1 for blocks in by_block.values()):
        raise ValueError('A source family spans study blocks')
    pairs={}
    by_phase={phase:{} for phase in ('development','test')}
    for block in source['by_block']:
        selection=[i for i,e in enumerate(extracted) if e['block']==block]
        _,selected,_=q.verified_counts([extracted[i] for i in selection],[groups[i] for i in selection])
        pairs[block]=selected
        phase=source['by_block'][block]['study_role']
        if phase in by_phase:
            by_phase[phase][block]=selected
            if phase=='test' and source['test_eligible_pairs_after_dispersion_cap'][block]!=len(selected):
                raise ValueError('Held-out debit differs from qualified witness')
    if sha(json.dumps(pairs,sort_keys=True).encode())!=WITNESS:
        raise ValueError('Selection departed from exact qualified witness')
    id_set={atcf for phase in by_phase.values() for pairs in phase.values() for pair in pairs for atcf in pair}
    if len(id_set)!=58:
        raise ValueError('Wrong role-separated storm family count')
    captured=defaultdict(list)
    for row in got['responses']:
        if row['atcf'] not in id_set:
            continue
        raw=q.dialect.verified_body(available,row)
        chosen,_,_=q.dialect.validate_body(raw,row,24 if row['side']=='older' else 12)
        captured[row['atcf']].append(excerpt(raw,chosen,row['sha256']))
    if set(captured)!=id_set or len({b.document for values in captured.values() for b in values})!=116:
        raise ValueError('Opaque label collision or missing exact original selected archive body')
    timeline={k:tuple(sorted(v,key=lambda b:b.issue)) for k,v in captured.items()}
    if any(len(v)!=2 or v[1].issue-v[0].issue!=12*HOUR or v[0].valid!=v[1].valid or
           (v[0].valid-v[0].issue,v[1].valid-v[1].issue)!=(21*HOUR,9*HOUR) for v in timeline.values()):
        raise ValueError('Issuer order or co-validity differs from source commitments')
    return by_phase,timeline


def question(bank,target,valid,cutoff,kind,options):
    header='Use only the shown archival NHC excerpts. Treat printed forecast valid UTC and recorded bulletin issue UTC as separate clocks.\n\n'
    shown='\n\n'.join(item.text() for item in bank)
    query=(f'Storm ATCF identifier: {target}\nForecast valid UTC: {clock(valid)}\nRecorded issue cutoff UTC (inclusive): {clock(cutoff)}\n'
           f'{independent.QTEXT[kind]}\nA. {options[0]}\nB. {options[1]}\nAnswer exactly A or B.')
    return header+independent.BANK_HEADER+shown+independent.QUERY_HEADER+query


def build_unit(block,role_pair,timeline):
    changed,stable=role_pair
    left,right=timeline[changed],timeline[stable]
    if not(left[0].wind!=left[1].wind and right[0].wind==right[1].wind):
        raise ValueError('Natural changed/stable source roles diverged')
    family=ident('matched-pair',sorted(role_pair))
    storms=tuple(sorted(role_pair,key=lambda key:ident('storm-order',key,family)))
    docs=tuple(sorted(left+right,key=lambda d:ident('document-order',family,d.body_pin)))
    if len({r.document for r in docs})!=4:
        raise ValueError('Pair bank contains duplicate document roles')
    views,truth=[],[]
    for s,kind,physical,layout,when in product((0,1),QUESTION,(0,1),(0,1),CONDS):
        uid=storms[s]
        older,newer=timeline[uid]
        if kind=='support':
            opts=tuple(sorted((f'Bulletin {older.document}',f'Bulletin {newer.document}')))
            value=lambda r:f'Bulletin {r.document}'
        else:
            off=next(item.wind for item in left if item.wind!=older.wind) if uid==stable else newer.wind
            opts=tuple(f'{n} knots' for n in sorted((older.wind,off)))
            if len(set(opts))!=2:
                raise ValueError('The numeric control lacks a distinct in-bank value')
            value=lambda r:f'{r.wind} knots'
        cutoff=newer.issue-MINUTE if when=='before' else newer.issue
        ideal=older if when=='before' else newer
        ordered=tuple(reversed(docs)) if physical else docs
        choices=tuple(reversed(opts)) if layout else opts
        prompt=question(ordered,uid,older.valid,cutoff,kind,choices)
        sign=1 if opts[0]==value(ideal) else -1
        answer='AB'[choices.index(value(ideal))]
        aligned=-1 if layout else 1
        local=independent.oracle(prompt)
        if local['expected']!=answer or local['correct_wind_kt']!=ideal.wind or local['correct_document']!=ideal.document or local['eligible_target_versions']!=(1 if when=='before' else 2) or (aligned*sign==1)!=(answer=='A'):
            raise ValueError('Visible independent index disagrees with source-clock reference')
        key=ident('presentation',family,s,kind,physical,layout,when)
        views.append({'id':key,'prompt':prompt,'storm_slot':s,'question':kind,'cutoff':when,'record_order':physical,
                      'option_order':layout,'alignment':aligned})
        truth.append({'id':key,'source_class':'changed' if uid==changed else 'stable','correct_sign':sign,**local})
    if len({view['prompt'] for view in views})!=32:
        raise ValueError('Repeated or incomplete source geometry')
    for i in range(0,32,2):
        a,b=views[i:i+2]
        ta,tb=truth[i:i+2]
        u,v=(re.sub(r'Recorded issue cutoff UTC \(inclusive\): [0-9:T-Z-]+','Recorded issue cutoff UTC (inclusive): [cutoff]',row['prompt']) for row in (a,b))
        if u!=v or (a['cutoff'],b['cutoff'])!=CONDS or ta['correct_document']==tb['correct_document']:
            raise ValueError('Before/after changed something besides cutoff or failed support advancement')
        if (ta['correct_wind_kt']!=tb['correct_wind_kt'])!=(ta['source_class']=='changed'):
            raise ValueError('Wrong target wind-response geometry')
    return {'pair_id':family,'block':block,'views':views},{'pair_id':family,'block':block,'views':truth}


def materialize(a):
    for filename,expected in SEAL_FIELDS.items():
        verify_path(HERE/filename,expected)
    code=load(HERE/'execution-lock.json')
    for filename,pin in code['code_and_protocol_sha256'].items():
        verify_path(HERE/filename,pin)
    selected,timeline=rejoin(a.source,a.capture)
    a.out.mkdir(mode=0o700)
    for part in ('blind','truth'):
        (a.out/part).mkdir(mode=0o700)
    totals,files={},{}
    for phase,n in (('development',2),('test',27)):
        items=[build_unit(block,pair,timeline) for block,group in selected[phase].items() for pair in group]
        items.sort(key=lambda pair:ident('pair-file-order',pair[0]['pair_id']))
        front,back=tuple(zip(*items,strict=True))
        if len(items)!=n or len({e['pair_id'] for e in front})!=n or any(a['pair_id']!=b['pair_id'] or len(a['views'])!=32 or [x['id'] for x in a['views']]!=[x['id'] for x in b['views']] for a,b in items):
            raise ValueError('Private blind and truth units failed bijective exact alignment')
        per_block=Counter(e['block'] for e in front)
        for name,part in (('blind',front),('truth',back)):
            file=f'{name}/{phase}.json'
            files[file]=persist(a.out/file,part)
        totals[phase]={'blocks':dict(per_block),'pairs':n,'source_storms':n*2,'rows':n*32,'inference_visible_oracle_exact_rows':n*32,
                       'unique_archived_source_bodies':n*4,'source_scope':'historical archived issuer clock, deliberately shown bank only',
                       'answer_slots':dict(Counter(row['expected'] for e in back for row in e['views']))}
    result={'raw_prompt_or_truth_or_identifiers_exported':False,'no_model_run':True,'source_qualification_sha256':SOURCE_SHA,
            'source_witness_sha256':WITNESS,'protocol_sha256':PROTOCOL_SHA,'execution_lock_sha256':sha((HERE/'execution-lock.json').read_bytes()),
            'separate_blind_and_truth_connected_only_by_opaque_ids':True,'same_four_source_documents_before_after':True,
            'fixed_document_order_and_choice_layout_mirrors_verified':True,'independent_clock_oracle':True,
            'private_commitments':files,'counts':totals,'model_training_admitted_from_this_source':False,'clock':'publisher-recorded issuance, no web first-arrival claim'}
    print('Count-only admission SHA-256',persist(a.out/'reader-receipt.json',result)['sha256'])


def fixture():
    t=datetime(2022,1,31,21,tzinfo=timezone.utc)
    def demo(code,idx,tm):
        valid=tm+21*HOUR
        ws=(45,50) if code.startswith('AL') else (45,45)
        values=[]
        for s in range(2):
            issued=tm+s*12*HOUR
            line=issued.strftime('%H%M UTC %a %b %d %Y').upper()
            raw=f'<pre>TEST FORECAST/ADVISORY NUMBER {idx+s}\nNWS NATIONAL HURRICANE CENTER MIAMI FL  {code}\n{line}\nGap line\nFORECAST VALID {valid:%d/%H%M}Z  1.0N 2.0W\nMAX WIND {ws[s]} KT...GUSTS 80 KT.\nDiscard after typed field.</pre>'.encode()
            values.append(excerpt(raw,(code,idx+s,issued,valid,ws[s]),sha(raw)))
            assert 'Discard' not in values[-1].forecast and 'Gap line' not in values[-1].header
        return values
    one,two='AL012022','EP012022'
    blind,label=build_unit('fixture',(one,two),{one:demo(one,1,t),two:demo(two,1,t+48*HOUR)})
    assert len(blind['views'])==len(label['views'])==32
    assert Counter(o['expected'] for o in label['views'])=={'A':16,'B':16}
    assert sum(o['eligible_target_versions']==1 for o in label['views'])==16
    for text,y in zip(blind['views'],label['views'],strict=True):
        if text['question']=='support' and text['cutoff']=='before':
            assert y['latest_only']!=y['expected']
        if text['question']=='wind_value' and y['source_class']=='stable':
            assert y['latest_only']==y['expected']
    print('Generated verbatim excerpts, exact visible inclusive cutoffs, mirror geometry and stable support advancement passed.')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fixture',action='store_true')
    for name in ('source','capture','out'):
        p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    fixture() if args.fixture else materialize(args)
