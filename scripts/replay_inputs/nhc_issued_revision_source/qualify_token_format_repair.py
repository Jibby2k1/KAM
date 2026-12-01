"""Audit issued NHC forecasts with two independent typed parsers and exact matching."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timedelta,timezone
from html import unescape
import itertools
from pathlib import Path
import re

from bs4 import BeautifulSoup
from fetch import HERE,LOCK,load,save,sha

UTC=timezone.utc
HOUR=timedelta(hours=1)
WEEKDAYS=('MON','TUE','WED','THU','FRI','SAT','SUN')
MONTHS=('JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC')
DT=r'(\d{4}) UTC ([A-Z]{3}) ([A-Z]{3}) (\d{1,2}) (\d{4})'
ID=r'(?:AL|EP|CP)\d{6}'
TITLE=re.compile(r'^.*\bFORECAST/ADVISORY NUMBER (\d+)$',re.M)
OFFICE=re.compile(r'^NWS NATIONAL HURRICANE CENTER MIAMI FL ('+ID+r')$',re.M)
ISSUE=re.compile('^'+DT+'$',re.M)
VALID=re.compile(r'^(FORECAST|OUTLOOK) VALID (\d{2})/(\d{4})Z(?= |\.\.\.|$)',re.M)
WIND=re.compile(r'^MAX WIND (\d{1,3}) KT(?:\.| |$)',re.M)
WMO=re.compile(r'^(?:WTNT2[1-5]|WTPZ2[1-5]) KNHC (\d{6})(?: +[A-Z]{3})?$',re.M)
ROUTE=re.compile(r'\b(?:MIA)?TCM(?:AT|EP)[1-5]\b')


class SourceFailure(ValueError):
    pass


def need(ok,tag):
    if not ok:
        raise SourceFailure(tag)


def normal(text):
    return '\n'.join(' '.join(row.split()) for row in text.upper().splitlines() if row.strip())


def pick_primary(raw):
    dom=BeautifulSoup(raw,'html.parser')
    blocks=[normal(block.get_text('',strip=False)) for block in dom.find_all('pre') if 'FORECAST/ADVISORY NUMBER' in block.get_text()]
    need(len(blocks)==1,'no unique original preformatted TCM')
    return blocks[0]


def pick_other(raw):
    # Separate parser on this fixed HTML envelope avoids relying on the DOM selector.
    txt=raw.decode('utf-8',errors='replace')
    blocks=[normal(unescape(re.sub(r'<[^>]*>','',block))) for block in re.findall(r'<pre\b[^>]*>(.*?)</pre\s*>',txt,re.I|re.S)]
    found=[block for block in blocks if any('FORECAST/ADVISORY NUMBER' in row for row in block.splitlines())]
    need(len(found)==1,'independent HTML stream lacks unique TCM')
    return found[0]


def one(rx,body,stage):
    hits=list(rx.finditer(body))
    need(len(hits)==1,stage)
    return hits[0]


def primary_parser(raw,expected,lead):
    clean=pick_primary(raw)
    title=one(TITLE,clean,'invalid archived advisory identity')
    office=one(OFFICE,clean,'invalid archived issuer identity')
    stamp=one(ISSUE,clean,'invalid archived bulletin issue timestamp')
    need(int(title[1])==expected['advisory_number'] and office[1]==expected['atcf'],'index and bulletin identity differ')
    need(title.start()<office.start()<stamp.start(),'bulletin issue date out of header order')
    need(not re.search(r'\b(?:SPECIAL|CORRECTED)\b',clean[:stamp.start()]),'special or corrected bulletin outside frozen scope')
    issue=datetime(int(stamp[5]),MONTHS.index(stamp[3])+1,int(stamp[4]),int(stamp[1][:2]),int(stamp[1][2:]),tzinfo=UTC)
    need(WEEKDAYS[issue.weekday()]==stamp[2] and issue==datetime.fromisoformat(expected['issue_utc']),'index and full-date issuer clock differ')
    valid=issue+(lead-3)*HOUR
    matches=list(VALID.finditer(clean))
    wanted=[(j,v) for j,v in enumerate(matches) if v[1]=='FORECAST' and v[2]==valid.strftime('%d') and v[3]==valid.strftime('%H%M')]
    need(len(wanted)==1,'no unique exact common-valid forecast block')
    i,start=wanted[0]
    block=clean[start.end():matches[i+1].start() if i+1<len(matches) else len(clean)]
    val=one(WIND,block,'no unique typed max wind in target forecast block')
    return (office[1],int(title[1]),issue,valid,int(val[1])),clean


def infer_date_from_valid(day,clock,issue):
    hh,mm=int(clock[:2]),int(clock[2:])
    start=(issue-3*HOUR).replace(hour=0,minute=0)
    possibilities=[(start+timedelta(days=n)).replace(hour=hh,minute=mm) for n in range(7)]
    valid=[item for item in possibilities if item.day==int(day) and issue<item<=issue+125*HOUR]
    need(len(valid)==1,'valid day token could not be resolved independently')
    return valid[0]


def independent_parser(raw,expected,lead):
    clean=pick_other(raw)
    lines=[row.split(' ') for row in clean.splitlines()]
    # The independent scan first matches the immutable office tokens, then reads its adjoining date line.
    head=[i for i,parts in enumerate(lines) if parts==['NWS','NATIONAL','HURRICANE','CENTER','MIAMI','FL',expected['atcf']]]
    need(len(head)==1 and 0<head[0]<len(lines)-1,'independent office position differs')
    j=head[0]
    number=lines[j-1]
    need(len(number)>=3 and number[-3:-1]==['FORECAST/ADVISORY','NUMBER'] and number[-1].isdigit(),'independent advisory number differs')
    issue_text=' '.join(lines[j+1])
    issue=datetime.strptime(issue_text,'%H%M UTC %a %b %d %Y').replace(tzinfo=UTC)
    need(issue==datetime.fromisoformat(expected['issue_utc']) and int(number[-1])==expected['advisory_number'],'independently scanned issue metadata disagree')
    wanted=[]
    for i,parts in enumerate(lines[j+2:],j+2):
        if not (len(parts)>=3 and parts[:2]==['FORECAST','VALID']):
            continue
        time_token=parts[2].partition('...')[0]
        day,clock,z=time_token[:2],time_token[3:7],time_token[-1]
        need(len(time_token)==8 and time_token[2]=='/' and z=='Z' and day.isdigit() and clock.isdigit(),'invalid chronological forecast position')
        valid=infer_date_from_valid(day,clock,issue)
        if int((valid-issue).total_seconds())!=(lead-3)*3600:
            continue
        values=[]
        for section in lines[i+1:]:
            if section[:2] in (['FORECAST','VALID'],['OUTLOOK','VALID']):
                break
            if section[:2]==['MAX','WIND']:
                need(len(section)>=4 and section[2].isdigit() and section[3].split('.')[0]=='KT','independent max wind units differ')
                values.append(int(section[2]))
        need(len(values)==1,'independent wind value multiplicity differs')
        wanted.append((expected['atcf'],int(number[-1]),issue,valid,values[0]))
    need(len(wanted)==1,'independent common valid target not unique')
    return wanted[0],clean


def validate_body(raw,expected,lead):
    a,clean_a=primary_parser(raw,expected,lead)
    b,clean_b=independent_parser(raw,expected,lead)
    need(a==b,'two independent typed bulletin parses disagree')
    need(0<a[4]<=250,'forecast numeric field outside typed specification')
    route=bool(ROUTE.search(clean_a) and ROUTE.search(clean_b))
    transport_mark=WMO.search(clean_a)
    # A routing header is only a metadata diagnostic, never a historical Internet-observation clock.
    return a,route,transport_mark is not None


def verified_body(work,receipt):
    raw=(work/'advisory'/(receipt['key']+'.html')).read_bytes()
    if len(raw)!=receipt['bytes'] or sha(raw)!=receipt['sha256']:
        raise ValueError('Source bulletin bytes changed after receipt')
    return raw


def source_events(work,plan,receipt):
    rows=defaultdict(dict)
    for item in receipt['responses']:
        rows[item['block'],item['atcf']][item['side']]=item
    counters={name:Counter() for name in plan['diagnostics']}
    candidates=[]
    for (block,atcf),pair in rows.items():
        diag=counters[block]
        diag['selected_storm_pairs']+=1
        if set(pair)!= {'older','newer'} or any(p['status']!='ok' for p in pair.values()):
            diag['incomplete_transport_pairs']+=1
            continue
        parsed=[]
        try:
            for side,lead in [('older',24),('newer',12)]:
                body=pair[side]
                outcome,has_route,has_wmo=validate_body(verified_body(work,body),body,lead)
                parsed.append(outcome)
                diag['bodies_with_matching_index_and_bulletin_issue']+=1
                diag['bodies_with_tcm_routing_marker']+=has_route
                diag['bodies_with_numeric_wmo_group']+=has_wmo
            older,newer=parsed
            need(older[0]==newer[0]==atcf and newer[1]==older[1]+2 and newer[2]-older[2]==12*HOUR and older[3]==newer[3],'old and new forecasts do not share a unique exact target')
            need(older[2]<newer[2]<older[3],'target ordering differs from documented issue semantics')
        except SourceFailure as exc:
            diag[str(exc)]+=1
            continue
        except (UnicodeError,ValueError,IndexError):
            diag['outside supported source serialization']+=1
            continue
        changed=older[4]!=newer[4]
        diag['eligible_pairs']+=1
        diag['changed']+=changed
        diag['stable']+=not changed
        candidates.append({'block':block,'atcf':atcf,'changed':changed,'bin':older[4]//20,
                           'start':older[2],'newer':newer[2],'valid':older[3],
                           'commitments':frozenset(v['sha256'] for v in pair.values())})
    return candidates,counters


def shared_identity(a,b):
    return a['atcf']==b['atcf'] or bool(a['commitments'] & b['commitments'])


def close_in_block(a,b):
    return a['block']==b['block'] and (max(a['start'],b['start'])<=min(a['valid'],b['valid']) or abs(a['start']-b['start'])<=48*HOUR)


def days(event):
    return {event['start'].date(),event['newer'].date()}


def components(events,conservative):
    groups=[{i} for i in range(len(events))]
    for i,j in itertools.combinations(range(len(events)),2):
        if shared_identity(events[i],events[j]) or conservative and close_in_block(events[i],events[j]):
            same=groups[i]|groups[j]
            for k in same:
                groups[k]=same
    return [min(g) for g in groups]


def match(events,groups):
    n=len(events)
    edges=[]
    for a,b in itertools.combinations(range(n),2):
        x,y=events[a],events[b]
        if x['block']==y['block'] and x['changed']!=y['changed'] and x['bin']==y['bin'] and groups[a]!=groups[b] and not (days(x)&days(y)):
            edges.append((a,b))
    def serial(items):
        used_groups=set()
        used_days=set()
        for a,b in items:
            for j in (a,b):
                if groups[j] in used_groups or days(events[j]) & used_days:
                    return False
                used_groups.add(groups[j]); used_days |= days(events[j])
        return True
    for size in range(n//2,-1,-1):
        winners=[w for w in itertools.combinations(edges,size) if serial(w)]
        if winners:
            return size,len(edges),len(set(groups))
    raise AssertionError('An empty eligible match always exists')


def audit(work,plan_path,out):
    frozen=load(HERE/'execution-lock.json')
    expected=load(plan_path,frozen['advisory_plan_sha256'])
    repair=load(HERE/'format-repair-lock.json')
    if sha(Path(__file__).read_bytes())!=repair['repaired_parser_sha256'] or sha((HERE/'qualify.py').read_bytes())!=frozen['parser_sha256']:
        raise ValueError('Original parser or mechanically repaired parser seal mismatch')
    if sha((HERE/'execution-lock.json').read_bytes())!=repair['original_execution_lock_sha256']:
        raise ValueError('Original execution seal differs')
    actual=load(work/'advisory-fetch.json')
    if any(any(row[field]!=item[field] for field in item) for row,item in zip(actual['responses'],expected['requests'],strict=True)) or actual['total_body_bytes']>4_000_000:
        raise ValueError('Live receipt does not preserve the fixed advisory scope')
    candidates,counters=source_events(work,expected,actual)
    if len({v['atcf'] for v in candidates})!=len(candidates):
        raise ValueError('Exact storm lineage crossed block roles')
    ordinary=components(candidates,False)
    careful=components(candidates,True)
    by={}
    ready=0
    for block in expected['diagnostics']:
        ix=[i for i,e in enumerate(candidates) if e['block']==block]
        base=match([candidates[i] for i in ix],[ordinary[i] for i in ix])
        strict=match([candidates[i] for i in ix],[careful[i] for i in ix])
        ready+=strict[0]>=1
        by[block]={'metadata':expected['diagnostics'][block], 'source_counts':dict(counters[block]),
            'typed_storms':len(ix),'raw_nonreused_pair_capacity':base[0],'raw_edges':base[1],
            'conservative_pair_capacity':strict[0],'conservative_edges':strict[1],'conservative_components':strict[2]}
    result={'scope_lock_sha256':LOCK,'advisory_plan_sha256':frozen['advisory_plan_sha256'],
        'execution_lock_sha256':sha((HERE/'execution-lock.json').read_bytes()),'advisory_receipt_sha256':sha((work/'advisory-fetch.json').read_bytes()),
        'total_response_body_bytes':actual['total_body_bytes'],'forecast_body_requests':len(actual['responses']),
        'forecast_body_successes':sum(x['status']=='ok' for x in actual['responses']),'strict_target_components':len(set(careful)),
        'blocks':by,'blocks_passing':ready,'required_blocks':3,'source_gate_passed':ready>=3,'model_or_reader_runs':0,
        'documented_publisher_issuance_only':True,'verified_historical_web_first_arrival_blocks':0,
        'original_unaltered_parser_result_sha256':repair['original_aggregate_sha256'],
        'format_repair_lock_sha256':sha((HERE/'format-repair-lock.json').read_bytes())}
    save(out,result)
    print(sha(out.read_bytes()),ready)


def fixture():
    old={'atcf':'AL012021','advisory_number':1,'issue_utc':'2021-01-31T21:00:00+00:00'}
    data=b'''<html><pre>TTAA00 KNHC DDHHMM
ZCZC MIATCMAT1 ALL
TEST FORECAST/ADVISORY NUMBER   1
NWS NATIONAL HURRICANE CENTER MIAMI FL  AL012021
2100 UTC SUN JAN 31 2021
FORECAST VALID 01/0600Z  99.1N 12.0W
MAX WIND 15 KT...GUSTS 25 KT.
FORECAST VALID 01/1800Z  89.1N 12.0W
MAX WIND 50 KT...GUSTS 60 KT.
FORECAST VALID 02/0600Z...DISSIPATED
OUTLOOK VALID 02/1800Z  79.1N 12.0W
MAX WIND 75 KT...GUSTS 99 KT.</pre></html>'''
    a,route,wmo=validate_body(data,old,24)
    assert a[4]==50 and a[3].isoformat()=='2021-02-01T18:00:00+00:00' and route and not wmo
    dissipated=data.replace(b'01/1800Z  89.1N 12.0W\nMAX WIND 50 KT...GUSTS 60 KT.',b'01/1800Z...DISSIPATED')
    for replacement in (data.replace(b'50 KT',b'50 MPH'),data.replace(b'2100 UTC',b'2000 UTC'),dissipated):
        try:
            validate_body(replacement,old,24)
        except SourceFailure:
            pass
        else:
            raise AssertionError('Changed unit or publisher time must fail')
    generated=[]
    for i,h in enumerate((0,25,80,160)):
        t=datetime(2022,5,1,3,tzinfo=UTC)+h*HOUR
        generated.append({'block':'fixture','atcf':f'fixture-{i}','changed':i%2==0,'bin':1,'start':t,'newer':t+12*HOUR,
                          'valid':t+21*HOUR,'commitments':{str(i)}})
    assert match(generated,components(generated,False))==(2,4,4)
    assert match(generated,components(generated,True))==(1,3,3)
    print('Two source parsers, month rollover, unit/clock rejection, dependence and matching fixture passed.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',action='store_true')
    for name in ('work','plan','out'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    fixture() if a.fixture else audit(a.work,a.plan,a.out)
