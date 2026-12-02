"""Use two exact readers and preserve aggregate source gates on ten pinned Fed editions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from hashlib import sha256
import calendar
import json
import os
from pathlib import Path
import re
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.parse import urlsplit
from urllib.request import Request,build_opener

from capture_metadata import HERE, NoRedirect, digest, html, need, read, tidy, write

ID_PREFIX = re.compile(r'^"([^"\r\n]+)"\s*(.*)$')
BARE_DESCRIPTION = re.compile(r'^"([A-Z0-9@]+):\s+(.*?)"\s*$')
VALUE = re.compile(r'^[+-]?\d+\.\d{4}$')
MISSING = {'', 'na', 'n.a.', '.', '--'}
NATIVE = re.compile(r'^https://www\.federalreserve\.gov/releases/g17/20\d{6}/ipdisk/ip_sa\.txt$')
HEADING = re.compile(r'^https://www\.federalreserve\.gov/releases/g17/20\d{6}/$')
WORDS = re.compile(r'[a-z0-9]+')


def tokens(s):
    return ' '.join(WORDS.findall(s.casefold()))


def checked(path,pin):
    need(digest(path.read_bytes())==pin,'source lock differs at '+path.name)
    return read(path)


def exact(s):
    if s.casefold() in MISSING:
        return None
    need(VALUE.fullmatch(s),'unrecognized native monthly decimal field')
    return Decimal(s)


def lexical(payload,codes,year):
    heads,records={},{}
    for line in payload.splitlines():
        label=BARE_DESCRIPTION.fullmatch(line)
        if label and label[1] in codes:
            need(label[1] not in heads,'duplicate published bare series description')
            heads[label[1]]=label[2]
            continue
        parsed=ID_PREFIX.fullmatch(line)
        if not parsed or parsed[1] not in codes:
            continue
        sid,tail=parsed.groups()
        if tail.startswith('"'):
            m=re.fullmatch(r'"(.*)"\s*',tail)
            need(m and sid not in heads,'invalid or duplicate documented native series description')
            heads[sid]=m[1]
            continue
        cols=tail.split()
        if cols and cols[0]==year:
            need(sid not in records and 1<=len(cols[1:])<=12,'invalid or duplicate native lexical year row')
            values=list(map(exact,cols[1:]))
            records[sid]=tuple(values+[None]*(12-len(values)))
    return heads,records


def fixed_layout(payload,codes,year):
    heads,records={},{}
    for line in payload.splitlines():
        if not line.startswith('"'):
            continue
        end=line.find('"',1)
        sid=line[1:end]
        if ':' in sid:
            off, words = sid.split(':', 1)
            if off in codes:
                need(off not in heads and words.startswith(' '),'invalid bare fixed series description')
                heads[off]=words.strip()
            continue
        if sid not in codes:
            continue
        second=line[end+1:].lstrip()
        if second.startswith('"'):
            need(sid not in heads and second.rstrip().endswith('"'),'invalid or duplicate fixed-reader series header')
            heads[sid]=second.rstrip()[1:-1]
            continue
        if line[16:20]!=year:
            continue
        need(line[:16].strip()==f'"{sid}"' and not line[20:25].strip() and sid not in records,
             'publication fixed record offsets changed')
        data=line[25:]
        need(0<len(data)<=120,'invalid published monthly field width')
        slots=[exact(data[i:i+10].strip()) for i in range(0,len(data),10)]
        records[sid]=tuple(slots+[None]*(12-len(slots)))
    return heads,records


def read_edition(raw, by_phase, phase, cutoff):
    text=raw.decode('utf-8-sig')
    year,month=cutoff.split('-')
    codes={row['documented_ip_code']:row for roster in by_phase.values() for row in roster}
    particular={row['documented_ip_code'] for row in by_phase[phase]}
    need(all(r['expected_native_sa_series_id']==f'IP.{c}.S' for c,r in codes.items()),
         'declared code label changed')
    headings, a=lexical(text,codes,year)
    bh, b=fixed_layout(text,codes,year)
    need(headings==bh and set(headings)==set(codes),'not every sealed native series ID appears in both readers')
    need(set(a)==set(b)==set(codes) and a==b,'native readers disagree on exact monthly fixed records')
    for sid,header in headings.items():
        descriptor=tokens(header)
        # Documented industry string must occur in the native title. Punctuation and
        # a trailing editorial truncation in the dictionary are ignored lexically.
        title=tokens(codes[sid]['title'])
        need(title in descriptor,'archived native title and locked taxonomy disagree')
        need(not any(t in descriptor for t in ('not seasonally adjusted','percent change','capacity utilization')),
             'wrong series type in native descriptor')
        version_claims=set(re.findall(r'\b(20\d{2})\s*=\s*100\b',header))
        need(not version_claims or version_claims=={'2017'},'native series base year disagrees with unit evidence')
    at=int(month)
    for sid in particular:
        months=a[sid]
        need(months[at-1] is not None and all(v is None for v in months[at:]),
             'selected native current-month/future availability disagrees with official catalog cutoff')
    return {codes[sid]['expected_native_sa_series_id']:a[sid] for sid in particular}, {sid:tokens(x) for sid,x in headings.items()}


def unit_preflight(raw, day):
    doc=html(raw)
    expected=datetime.fromisoformat(day)
    label=f'{calendar.month_name[expected.month]} {expected.day}, {expected.year}'
    dates=[tidy(x.get_text(' ',strip=True)) for x in doc.find_all(('div','span','p'))
           if x.find('div') is None and x.find('table') is None and re.search(r'Release Date:',x.get_text(' ',strip=True))]
    need(any(label in t[:200] for t in dates),'dated first issue metadata disagrees')
    # Only publication metadata is accessed. In the archive the seasonality label
    # is a tableunit span beside the thead rather than inside that heading.
    panes=[]
    for pane in doc.select('.data-table'):
        units=[tidy(x.get_text(' ',strip=True)).casefold() for x in pane.select('.tableunit')]
        heads=pane.select('thead')
        text=tidy(' '.join(h.get_text(' ',strip=True) for h in heads))
        if 'seasonally adjusted' in units and re.search(r'2017\s*=\s*100',text) and re.search(r'Industrial Production',text,re.I):
            panes.extend(heads)
    need(len(panes)==1,'published issue lacks explicit common base and SA index headings')
    p_labels, amended = set(),set()
    for cell in panes[0].select('th'):
        tags={a.get('title','').casefold() for a in cell.select('abbr[title]')}
        months=tags.intersection(m.casefold() for m in calendar.month_name if m)
        if 'preliminary' in tags:
            p_labels.update(months)
        if 'revised' in tags:
            amended.update(months)
    return {'expected_issue_date_confirmed':True,'published_seasonally_adjusted_base_2017_equals_100':True,
            'explicit_unique_preliminary_month_heading':sorted(p_labels), 'revised_month_headings':sorted(amended),
            'heading_only_table_observations_extracted':0}


def disposition(first,second,third):
    if first is None or second is None or third is None:
        return 'missing'
    if first==second==third:
        return 'stable'
    if second==third:
        return 'revised_with_confirmation'
    if first==second:
        return 'second_revision_first_change'
    if first==third:
        return 'reversal'
    return 'continued_change'


def classify(scores,roster,plan,criteria):
    output={}
    for phase,issues in plan['issue_paths'].items():
        counts=Counter()
        by_age=defaultdict(Counter)
        witnesses=defaultdict(lambda: {'industries':set(),'boundaries':set()})
        for i,(reference,first_day) in enumerate(issues[:plan['primary_birth_references_per_phase']]):
            position=int(reference[-2:])-1
            days=[item[1] for item in issues[i:i+3]]
            need(len(days)==3 and days[0]==first_day,'native opportunities changed')
            for row in roster[phase]:
                sid=row['expected_native_sa_series_id']
                outcome=disposition(*(scores[d][sid][position] for d in days))
                by_age[reference][outcome]+=1
                counts[outcome]+=1
                witnesses[outcome]['industries'].add(sid)
                witnesses[outcome]['boundaries'].add(days[1])
        exact_counts={k:{key:len(val) for key,val in supports.items()} for k,supports in witnesses.items()}
        floors={outcome:counts[outcome]>=criteria[count_key] and
                       exact_counts.get(outcome,{}).get('industries',0)>=criteria['minimum_distinct_series_per_class'] and
                       exact_counts.get(outcome,{}).get('boundaries',0)>=criteria['minimum_distinct_revision_boundaries_per_class']
                for outcome,count_key in [('stable','minimum_stable'),('revised_with_confirmation','minimum_revised')]}
        need(sum(counts.values())==48,'whole-series reference-month total changed')
        output[phase]={'whole_components':sum(counts.values()),'counts':counts,'per_reference_month':dict(by_age),
                       'distinct_supports':exact_counts,'registered_floors':floors,'passed':all(floors.values())}
    return output


class BodyTransfer:
    def __init__(self, caps):
        self.cap=caps
        self.total=0
        self.history=[]
        self.last=None
        self.opener=build_opener(NoRedirect())

    def get(self,key,source,is_heading,work):
        url=source['pinned_url']
        need((HEADING if is_heading else NATIVE).fullmatch(url),'unexpected native body route')
        need(len(self.history)<self.cap['total_bodies'],'locked request count reached')
        key_type='heading' if is_heading else 'SA-observation'
        info={'object':key,'kind':key_type,'url':url,'bytes_read':0}
        self.history.append(info)
        pin=source['expected_headers']
        per=self.cap['per_unit_header_body_bytes'] if is_heading else self.cap['per_observation_body_bytes']
        if self.last is not None:
            sleep(max(0,self.cap['minimum_seconds_between_requests']-(monotonic()-self.last)))
        self.last=monotonic()
        hdr={'User-Agent':'KAM research frozen-source validation (+https://github.com/Jibby2k1/KAM)',
             'Accept-Encoding':'identity'}
        if 'etag' in pin:
            hdr['If-Match']=pin['etag']
        if 'last-modified' in pin and 'etag' not in pin:
            hdr['If-Unmodified-Since']=pin['last-modified']
        try:
            response=self.opener.open(Request(url,headers=hdr,method='GET'),timeout=self.cap['timeout_seconds'])
        except (HTTPError,URLError) as e:
            info['status']=getattr(e,'code','network-error')
            raise ValueError(f'{key} conditional transfer {info["status"]}') from None
        with response as stream:
            info['status']=stream.status
            need(stream.status==200 and stream.geturl()==url and stream.headers.get('Content-Encoding','identity')=='identity',
                 'native response URL, status or encoding changed')
            for name in ('etag','content-length','last-modified','content-type'):
                need(name not in pin or stream.headers.get(name)==pin[name],'native header disagrees at '+name)
            announced=stream.headers.get('Content-Length')
            remaining=min(self.cap['maximum_total_body_bytes']-self.total,per)
            need(remaining>0 and (not announced or 0<int(announced)<=remaining),'native budget or announced size')
            need(is_heading or announced is not None,'the native observation object has no exact length')
            b=stream.read(remaining)
            info['bytes_read']=len(b)
            self.total+=len(b)
            need((len(b)==int(announced) if announced else len(b)<remaining) and len(b)>0,
                 'short read or unverified capped response')
        candidate=work/(key+('.html' if is_heading else '.txt'))
        temp=candidate.with_suffix(candidate.suffix+'.partial')
        with temp.open('xb') as f:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        temp.chmod(0o600)
        temp.rename(candidate)
        info['body_sha256']=sha256(b).hexdigest()
        return b


def run(intake,out,prior_heading,prior_source):
    plan=read(HERE/'metadata-plan.json')
    criteria=read(HERE/'native-v1-plan.json')
    admission=read(intake)
    need(admission['sealed_native_readiness'] is True and not admission['errors'] and
         admission['native_plan_sha256']==digest((HERE/'native-v1-plan.json').read_bytes()) and
         admission['fixed_roster_sha256']==criteria['fixed_roster_sha256'],'exact native phase admission absent')
    roster=checked(HERE/'locked-metadata-v1/fixed-industry-roster.json',criteria['fixed_roster_sha256'])
    by_date=admission['narrow_sa_data_routes']
    unit_rows=admission['unit_heading_routes']
    transfer=BodyTransfer(criteria['native_stage_caps'])
    if prior_heading:
        try1 = checked(prior_heading/'source-validation.json',
                       '16abafca08073e9da5d9038f0faf5e3111594f8cd701a8fc6fc4fa11575197cd')
        need(try1['actual_native_observation_bodies']==0 and len(try1['native_transport'])==1 and
             try1['archive_native_readiness_sha256']==digest(intake.read_bytes()),'unsupported native heading repair history')
        transfer.history=try1['native_transport'].copy()
        transfer.total=try1['native_bytes_total']
    if prior_source:
        need(prior_heading is not None,'recovery requires both earlier exact attempts')
        try2=checked(prior_source/'source-validation.json',
            '32b4a785046308be010d36330db89146a0e6bf6c7a8074a0349aadd7ecdb3eb8')
        need(try2['actual_native_observation_bodies']==1 and try2['two_exact_readers_assessed_editions']==0 and
             len(try2['native_transport'])==3 and try2['native_transport'][:1]==transfer.history and
             try2['archive_native_readiness_sha256']==digest(intake.read_bytes()),'unsupported bare-format repair history')
        transfer.history=try2['native_transport'].copy()
        transfer.total=try2['native_bytes_total']
    out.mkdir(mode=0o700)
    private=out/'native-private'
    private.mkdir(mode=0o700)
    scores={}
    unit={}
    titles=None
    findings={}
    errors={}
    # First prove both source types independently before any ASCII observations.
    def retained(old, key, suffix):
        path=old/'native-private'/(key+suffix)
        oldrow,=[r for r in transfer.history if r['object']==key]
        raw=path.read_bytes()
        need(digest(raw)==oldrow['body_sha256'] and len(raw)==oldrow['bytes_read'],'cached source changed')
        return raw

    try:
        for phase, rec in unit_rows.items():
            if prior_heading and phase=='development':
                raw=retained(prior_heading,'development-unit-heading','.html')
            elif prior_source and phase=='held':
                raw=retained(prior_source,'held-unit-heading','.html')
            else:
                raw=transfer.get(phase+'-unit-heading',rec,True,private)
            unit[phase]=unit_preflight(raw,rec['issue_day'])
        for i in range(5):
            for phase,series in plan['issue_paths'].items():
                ref,day=series[i]
                item=by_date[day]
                need(item['phase']==phase and item['cutoff_reference_month']==ref,'archive identity assignment changed')
                if prior_source and phase=='development' and i==0:
                    raw=retained(prior_source,day,'.txt')
                else:
                    raw=transfer.get(day,item,False,private)
                scores[day],headers=read_edition(raw,roster,phase,ref)
                if titles is None:
                    titles=headers
                need(headers==titles,'native series descriptors drift across the ten locked editions')
        findings=classify(scores,roster,plan,criteria)
    except (ValueError,TypeError,TimeoutError,UnicodeError,KeyError) as exc:
        errors['native_source_gate']=str(exc)
    summary={'archive_native_readiness_sha256':digest(intake.read_bytes()),'fixed_roster_sha256':criteria['fixed_roster_sha256'],
       'protocol_sha256':digest((HERE/'native-v1-plan.json').read_bytes()),'publisher_unit_checks':unit,
       'native_transport':transfer.history,'native_bytes_total':transfer.total,'no_retries':True,
       'actual_native_observation_bodies':sum(x['kind']=='SA-observation' and 'body_sha256' in x for x in transfer.history),
       'two_exact_readers_assessed_editions':len(scores),'exact_type_and_whole_component_gate_passed':bool(findings) and all(
           x['passed'] for x in findings.values()) and not errors,'findings':findings,'errors':errors,
       'native_numeric_observations_exported':0,'prompts_or_models_scored':0,'hpg_jobs':0}
    write(out/'source-validation.json',summary)
    print('E187 native editions parsed',len(scores),'gate',summary['exact_type_and_whole_component_gate_passed'],'errors',len(errors))


def fixture():
    phase=['development','held']
    sid=['IP.G3251.S','IP.G3111.S']
    names=['Basic chemical','Animal food']
    raw_codes=['G3251','G3111']
    fake={p:[{'expected_native_sa_series_id':s,'documented_ip_code':c,'title':n}]
          for p,s,c,n in zip(phase,sid,raw_codes,names,strict=True)}
    rows=[]
    for c,n in zip(raw_codes,names,strict=True):
        rows.append(f'"{c}: Industrial Production: {n} seasonally adjusted 2017=100"')
        rows.append(f'"{c}"'.ljust(16)+'2025'+' '*5+''.join(v.rjust(10) for v in ['1.0000','4.5500','-1.1250']))
    data='\n'.join(rows).encode()
    lhs, titles=read_edition(data,fake,'held','2025-03')
    need(lhs[sid[1]][2]==Decimal('-1.1250') and len(titles)==2,'generated native replay mismatch')
    for broken in (data.replace(b'4.5500',b'4.55'), data.replace(b'2017=100',b'2022=100'),data.replace(b'Animal food',b'Other industry'),
                   data.replace(b'     '+b'    1.0000',b'      '+b'    1.0000')):
        try:
            read_edition(broken,fake,'held','2025-03')
        except ValueError:
            pass
        else:
            raise ValueError('invalid generated precision/layout/source was accepted')
    need([disposition(*v) for v in [(1,1,1),(1,2,2),(1,1,2),(1,2,1),(1,2,3),(1,None,1)]]==[
        'stable','revised_with_confirmation','second_revision_first_change','reversal','continued_change','missing'],
        'whole-component decision branches differ')
    heading=b'<p>Release Date: May 15, 2025</p><div class="data-table"><span class="tableunit">Seasonally adjusted</span><table><thead><tr><th>Industrial Production</th><th>2017=100</th><th><abbr title="april">Apr</abbr><abbr title="preliminary">p</abbr></th></tr></thead><tbody><td>999</td></tbody></table></div>'
    assert unit_preflight(heading,'2025-05-15')['heading_only_table_observations_extracted']==0
    assert unit_preflight(heading,'2025-05-15')['explicit_unique_preliminary_month_heading']==['april']
    print('Generated E187 readers, heading and six disposition classes passed.')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--fixture',action='store_true')
    cli.add_argument('--intake',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--prior-heading',type=Path)
    cli.add_argument('--prior-source',type=Path)
    p=cli.parse_args()
    if p.fixture:
        fixture()
    else:
        run(p.intake,p.out,p.prior_heading,p.prior_source)
