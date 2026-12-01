"""Independently parse NHC role answers from the final prompt's visible bytes."""
from datetime import datetime,timedelta,timezone
import re

UTC=timezone.utc
BANK_HEADER='Shown historical bulletins\n'
QUERY_HEADER='\nQuestion\n'
DOC=re.compile(r'^Bulletin (D[0-9A-F]{8})\n',re.M)
TITLE=re.compile(r'^.*FORECAST/ADVISORY NUMBER (\d+)$',re.M)
OFFICE=re.compile(r'^NWS (?:TPC/)?NATIONAL HURRICANE CENTER MIAMI FL (AL|EP)(\d{6})$',re.M)
WIND=re.compile(r'^MAX WIND (\d{1,3}) KT(?:\.| |$)',re.M)
O_DATE=re.compile(r'^(\d{4}) UTC ([A-Z]{3}) ([A-Z]{3}) (\d{1,2}) (\d{4})$',re.M)
VALID=re.compile(r'^FORECAST VALID (\d{2})/(\d{4})Z(?= |\.{3}|$)',re.M)
KEY=re.compile(r'^Storm ATCF identifier: ((?:AL|EP)\d{6})\nForecast valid UTC: ([0-9T:Z-]+)\nRecorded issue cutoff UTC \(inclusive\): ([0-9T:Z-]+)\n')
ANSWERS=re.compile(r'\nA\. ([^\n]+)\nB\. ([^\n]+)\nAnswer exactly A or B\.\Z')
MONTH={s:i for i,s in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split(),1)}
QTEXT={'support':'Which offered bulletin is the latest shown matching this forecast issued at or before the cutoff?',
       'wind_value':'What maximum sustained wind, in knots, is printed in the latest shown matching forecast issued at or before the cutoff?'}


def must(x,reason):
    if not x:
        raise ValueError(reason)


def only(regex,text):
    hits=list(regex.finditer(text))
    must(len(hits)==1,'Ambiguous or missing exact visible field')
    return hits[0].groups()


def query_datetime(text):
    return datetime.strptime(text,'%Y-%m-%dT%H:%MZ').replace(tzinfo=UTC)


def visible_records(text):
    documents=list(DOC.finditer(text))
    must(len(documents)==4 and len({m[1] for m in documents})==4,'Expected four exact document labels')
    found=[]
    for i,label in enumerate(documents):
        chunk=text[label.end():documents[i+1].start() if i+1<len(documents) else len(text)]
        header,sep,forecast=chunk.partition('\nForecast excerpt\n')
        must(sep,'No exact header/forecast excerpt boundary')
        head='\n'.join(' '.join(row.strip().split()) for row in header.splitlines())
        tail='\n'.join(' '.join(row.strip().split()) for row in forecast.splitlines())
        only(TITLE,head)
        basin,ident=only(OFFICE,head)
        hhmm,_dayname,month,day,year=only(O_DATE,head)
        issued=datetime(int(year),MONTH[month],int(day),int(hhmm[:2]),int(hhmm[2:]),tzinfo=UTC)
        issue_day=issued.date()
        valid_day,valid_hm=only(VALID,tail)
        valid_pairs=[issue_day+timedelta(days=x) for x in range(3)]
        matches=[d for d in valid_pairs if d.day==int(valid_day)]
        must(len(matches)==1,'Cannot identify forecast valid date within documented lead windows')
        d=matches[0]
        valid=datetime(d.year,d.month,d.day,int(valid_hm[:2]),int(valid_hm[2:]),tzinfo=UTC)
        must((valid-issued) in (timedelta(hours=9),timedelta(hours=21)),'Displayed forecast not a fixed 24/12-hour shared valid case')
        wind,=only(WIND,tail)
        found.append({'document':label[1],'atcf':basin+ident,'issue':issued,'valid':valid,'wind':int(wind)})
    must(len({(o['atcf'],o['valid'],o['issue']) for o in found})==4,'Duplicate exact advisory key')
    return found


def parsed(prompt):
    prior,separator,tail=prompt.partition(BANK_HEADER)
    data,boundary,question=tail.partition(QUERY_HEADER)
    must(separator and boundary and prior.startswith('Use only the shown archival'), 'Visible prompt framing differs')
    clock=KEY.match(question)
    options=ANSWERS.search(question)
    must(clock and options and options[1]!=options[2],'Malformed typed query or two-way options')
    stem=question[clock.end():options.start()]
    choices=[k for k,v in QTEXT.items() if stem==v]
    must(len(choices)==1,'Unknown exact support/value question')
    kind=choices[0]
    return visible_records(data),clock[1],query_datetime(clock[2]),query_datetime(clock[3]),kind,(options[1],options[2])


def oracle(prompt):
    records,atcf,valid,cutoff,kind,choices=parsed(prompt)
    matches=[row for row in records if (row['atcf'],row['valid'])==(atcf,valid)]
    ordered=sorted(matches,key=lambda o:o['issue'])
    must(len(ordered)==2 and ordered[1]['issue']-ordered[0]['issue']==timedelta(hours=12),'Expected both recorded target versions in bank')
    eligible=[row for row in ordered if row['issue']<=cutoff]
    must(len(eligible) in (1,2),'No applicable archived target support')
    selected=eligible[-1]
    if kind=='support':
        must(set(choices)=={f"Bulletin {r['document']}" for r in ordered},'Support options differ from target versions')
        transform=lambda row:f"Bulletin {row['document']}"
    else:
        transform=lambda row:f"{row['wind']} knots"
        must(set(choices)<={transform(row) for row in records},'Wind option is outside shown forecast bank')
    convert=lambda row:'AB'[choices.index(transform(row))] if transform(row) in choices else None
    return {'expected':convert(selected),'correct_document':selected['document'],'correct_wind_kt':selected['wind'],
            'eligible_target_versions':len(eligible),'latest_only':convert(ordered[-1]),
            'first_visible_matching':convert(matches[0]),'last_visible_matching':convert(matches[-1])}
