"""Bounded official CRAN metadata scout with no distribution retrieval."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import signal
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from urllib.error import HTTPError, URLError
from urllib.request import build_opener,HTTPRedirectHandler,ProxyHandler,Request

from read_rds_character_table import table

HERE=Path(__file__).resolve().parent
STUDY='kam-e293-cran-retained-publication-clock-v1'
ROSTER_SHA='1d34b283e61e886ce531948f0204a2b98859ee31d071677522244018a8e57a6a'
PROTOCOL_SHA='99ed0f4ea8aa719154eaa6d357bdfe61b3ae03011173de8767b4277279e28190'
HOST='https://cran.r-project.org'
MAX_GETS=16
TOTAL_CAP=13<<18
SECONDS=240
RESPONSE_SECONDS=10
CAPS={'description':64<<10,'refman':512<<10,'archive_rds':64<<10,'listing':192<<10}
MIME={'description':{'text/plain','application/octet-stream','text/x-dcf'},
      'refman':{'text/html'},
      'archive_rds':{'application/octet-stream','application/x-r-data','application/x-rds',
                     'application/x-xz','application/gzip','application/x-gzip'},
      'listing':{'text/html'}}
AGENT='KAM-CRAN-Source-Research/1.0 (+https://github.com/Jibby2k1/KAM)'
FIELDS={'Package','Version','Repository','Date/Publication'}
NAME=re.compile(r'[A-Za-z][A-Za-z0-9.]{0,78}[A-Za-z0-9]\Z')
VERSION=re.compile(r'[0-9]{1,9}(?:[.-][0-9]{1,9}){1,15}\Z')
TIME=re.compile(r'(?P<plain>[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2})(?: UTC| GMT| Z|Z| \+0000|\+00:00)\Z')


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def pack(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode()


def year_clock(value):
    if value is None:
        return None
    if not isinstance(value,str) or not (match:=TIME.fullmatch(value)):
        raise ValueError('publication field is not an exact supported UTC timestamp')
    parsed=datetime.fromisoformat(match['plain'])
    return parsed.replace(tzinfo=timezone.utc)


def compare_version(raw):
    need(isinstance(raw,str) and VERSION.fullmatch(raw),'invalid R raw version')
    n=[int(x) for x in re.split('[.-]',raw)]
    while n and not n[-1]:
        n.pop()
    return tuple(n)


def parse_dcf(raw):
    output={}
    for line in raw.splitlines():
        if not line or line[:1] in (b' ',b'\t'):
            continue
        name,sep,value=line.partition(b':')
        if not sep or name not in {k.encode() for k in FIELDS}:
            continue
        key=name.decode()
        need(key not in output,'repeated projected DCF field')
        output[key]=value.strip().decode('ascii')
    return output


class Examiner(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.head=''
        self.read_head=False
        self.table=None
        self.matching_tables=[]
        self.cells=None
        self.cell_index=None
        self.listing=set()

    def handle_starttag(self,tag,attrs):
        if tag=='a':
            href=dict(attrs).get('href','')
            if href and '/' not in href and href.endswith('.tar.gz'):
                self.listing.add(href)
        elif tag=='h1':
            self.read_head=True
        elif tag=='table':
            if self.table is None:
                self.table={}
        elif tag=='tr' and self.table is not None:
            self.cells=[]
        elif tag in ('td','th') and self.cells is not None:
            self.cell_index=len(self.cells)
            self.cells.append('')

    def handle_endtag(self,tag):
        if tag=='h1':
            self.read_head=False
        elif tag in ('td','th'):
            self.cell_index=None
        elif tag=='tr' and self.cells is not None:
            if len(self.cells)==2 and self.cells[0].strip() in FIELDS:
                k=self.cells[0].strip()
                if k in self.table:
                    raise ValueError('duplicate scoped table field')
                self.table[k]=self.cells[1].strip()
            self.cells=None
        elif tag=='table' and self.table is not None:
            if FIELDS-{'Package'}<=self.table.keys():
                self.matching_tables.append(self.table)
            self.table=None

    def handle_data(self,s):
        if self.read_head:
            self.head+=s
        if self.cells is not None and self.cell_index is not None and (
            self.cell_index==0 or self.cell_index==1 and self.cells[0].strip() in FIELDS):
            self.cells[self.cell_index]+=s


def package_fields(fields,name):
    if FIELDS-fields.keys():
        return None
    need(fields['Package']==name and fields['Repository']=='CRAN','typed package source differs from exact authority')
    return fields['Version'],compare_version(fields['Version']),year_clock(fields['Date/Publication'])


def parse_refman(raw,package):
    h=Examiner()
    h.feed(raw.decode('utf-8'))
    h.close()
    rows=h.matching_tables
    if not rows:
        return None
    need(len(rows)==1,'ambiguous candidate current DESCRIPTION tables')
    fields=rows[0]
    if 'Package' not in fields and re.search(r'Package\s+\{'+re.escape(package)+r'\}',h.head):
        fields['Package']=package
    return package_fields(fields,package)


def parse_listing(raw,package):
    h=Examiner()
    h.feed(raw.decode('utf-8'))
    h.close()
    entries=set()
    for name in h.listing:
        if name.startswith(package+'_'):
            version=name[len(package)+1:-7]
            compare_version(version)
            entries.add(version)
    return entries


class Stop(Exception):
    def __init__(self,reason):
        self.reason=reason


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def timeout(*unused):
    raise TimeoutError('individual official request elapsed limit')


def registered_path(root,name):
    need(NAME.fullmatch(name),'unsafe or unregistered package field')
    if root=='description':
        return f'/web/packages/{name}/DESCRIPTION'
    if root=='refman':
        return f'/web/packages/{name}/refman/{name}.html'
    if root=='archive_rds':
        return f'/src/contrib/Archive/{name}/PACKAGES.rds'
    if root=='listing':
        return f'/src/contrib/Archive/{name}/'
    raise ValueError('unregistered metadata route')


class Capture:
    def __init__(self):
        self.epoch=monotonic()
        self.last=None
        self.bytes=0
        self.n=0
        self.records=[]
        self.client=build_opener(ProxyHandler({}),RejectRedirect())

    def fetch(self,root,name,slot):
        if self.last is not None:
            sleep(max(0,1-(monotonic()-self.last)))
        elapsed=monotonic()-self.epoch
        if self.n>=MAX_GETS or elapsed>=SECONDS:
            raise Stop('maximum_calls_or_wallclock')
        url=HOST+registered_path(root,name)
        self.n+=1
        self.last=monotonic()
        previous=signal.signal(signal.SIGALRM,timeout)
        signal.setitimer(signal.ITIMER_REAL,min(RESPONSE_SECONDS,SECONDS-elapsed))
        row={'route':root,'sentinel_slot':slot}
        try:
            req=Request(url,headers={'Accept-Encoding':'identity','User-Agent':AGENT,'Accept':', '.join(sorted(MIME[root]))})
            with self.client.open(req,timeout=RESPONSE_SECONDS) as body:
                row['status']=body.status
                row['last_modified_transport_header_present']=body.headers.get('Last-Modified') is not None
                row['etag_present']=body.headers.get('ETag') is not None
                mime=body.headers.get_content_type()
                if (body.geturl()!=url or body.status!=200 or body.headers.get('Content-Encoding','identity')!='identity'
                    or mime not in MIME[root]):
                    raise Stop('unexpected_transport_mime_or_identity')
                cap=min(CAPS[root],TOTAL_CAP-self.bytes)
                declared=body.headers.get('Content-Length')
                if declared is not None and (not declared.isdecimal() or not 0<int(declared)<=cap):
                    raise Stop('declared_http_size_exceeds_envelope')
                if cap<=0:
                    raise Stop('aggregate_body_limit_reached')
                data=body.read(cap)
                self.bytes+=len(data)
                row['body_bytes']=len(data)
                if not data or (declared is None and len(data)==cap) or (declared is not None and len(data)!=int(declared)):
                    raise Stop('decoded_http_size_exceeds_or_disagrees')
                row['sha256']=digest(data)
                return data,body.headers.get('Last-Modified')
        except HTTPError as err:
            row['status']=err.code
            err.close()
            if err.code in (404,410):
                return None,None
            raise Stop('http_access_or_transport_stop') from None
        except (URLError,OSError,TimeoutError) as err:
            row['error_class']=type(err).__name__
            raise Stop('network_transport_stop') from None
        finally:
            self.records.append(row)
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,previous)


def archives(raw,versions,package,current):
    if raw is None:
        return {'archive_index_state':'missing','sentinel_clock_ready':False}
    try:
        fields,rows=table(raw)
    except (ValueError,UnicodeDecodeError,TypeError,AttributeError):
        return {'archive_index_state':'unsupported_serialization_or_schema','sentinel_clock_ready':False}
    counts={'archive_index_state':'parsed_plain_character_table','archive_rows':len(rows),
            'archive_schema_has_package':'Package' in fields,'archive_schema_has_version':'Version' in fields,
            'archive_schema_has_repository':'Repository' in fields,'archive_schema_has_explicit_publication':'Date/Publication' in fields,
            'archive_rows_with_typed_identity':0,'archive_rows_with_exact_publication_and_repository':0,
            'archive_identity_matches_complete_listing':False,'known_lower_archived_rows_below_current':0,
            'valid_clock_order':False,'sentinel_clock_ready':False}
    if not {'Package','Version'}<=fields:
        return counts
    identities=[]
    clocked=[]
    malformed_clock=0
    for row in rows:
        try:
            need(row['Package']==package,'archive typed name differs')
            raw_version=row['Version']
            v=compare_version(raw_version)
            identities.append((raw_version,v))
        except ValueError:
            continue
        if row.get('Repository')=='CRAN' and row.get('Date/Publication') is not None:
            try:
                published=year_clock(row['Date/Publication'])
                if published is not None:
                    clocked.append((v,published))
            except ValueError:
                malformed_clock+=1
    counts['archive_rows_with_malformed_publication']=malformed_clock
    counts['archive_rows_with_typed_identity']=len(identities)
    counts['archive_rows_with_exact_publication_and_repository']=len(clocked)
    keys={v for _,v in identities}
    exact_membership=versions is not None and len(identities)==len(rows)==len(keys)==len(versions) and (
        {raw_v for raw_v,_ in identities}==versions)
    counts['archive_identity_matches_complete_listing']=exact_membership
    if current:
        _,current_v,current_time=current
        lower=sorted((v,t) for v,t in clocked if v<current_v and t<current_time)
        monotone=all(a[1]<b[1] for a,b in zip(lower,lower[1:]))
        counts['known_lower_archived_rows_below_current']=len(lower)
        counts['valid_clock_order']=monotone and len(lower)>=2
        counts['sentinel_clock_ready']=exact_membership and counts['valid_clock_order']
    return counts


def inspect_sentinel(client,package,role,i):
    slot=f'{role}-{i+1}'
    data,transport=client.fetch('description',package,slot)
    current=package_fields(parse_dcf(data),package) if data is not None else None
    route='description'
    if current is None:
        route='refman'
        data,transport=client.fetch('refman',package,slot)
        current=parse_refman(data,package) if data is not None else None
    data,_=client.fetch('archive_rds',package,slot)
    listing,_=client.fetch('listing',package,slot)
    versions=parse_listing(listing,package) if listing is not None else None
    from email.utils import parsedate_to_datetime
    present=transport is not None
    transport_difference=None
    if present and current:
        try:
            transport_difference=parsedate_to_datetime(transport)!=current[2]
        except (TypeError,ValueError):
            pass
    return {'role':role,'sentinel_slot':slot,'qualified_current_clock':current is not None,
            'current_route':route if current is not None else None,
            'current_publication_differs_from_transport_last_modified':transport_difference,
            'listing_retained_identity_count':len(versions) if versions is not None else None,
            **archives(data,versions,package,current)}


def verified_input(path,target):
    raw=path.read_bytes()
    need(digest(raw)==target,'frozen public protocol or private pilot roster changed')
    return raw


def run(a):
    verified_input(HERE/'PROTOCOL_E293.md',PROTOCOL_SHA)
    src=json.loads(verified_input(a.roster,ROSTER_SHA))
    roles=('development','held')
    need(src['study']==STUDY and src['sentinels_per_role']==2,'registered role split changed')
    pkgs=sum((src[role] for role in roles),[])
    need(all(len(src[role])==6 for role in roles) and all(NAME.fullmatch(pkg) for pkg in pkgs) and
         len({pkg.casefold() for pkg in pkgs})==12,'private package identity roster count changed')
    need(a.output.parent.stat().st_mode&0o077==0 and not a.output.exists(),'owner-only new safe output')
    client=Capture()
    results=[]
    stop=None
    try:
        for role in roles:
            for i,package in enumerate(src[role][:2]):
                results.append(inspect_sentinel(client,package,role,i))
    except Stop as err:
        stop=err.reason
    except (ValueError,UnicodeDecodeError) as err:
        stop='authoritative_metadata_projection_failed'
    success=stop is None and len(results)==4 and all(r['sentinel_clock_ready'] for r in results)
    report={'study':STUDY,'status':'sentinel_clock_qualified' if success else 'source_clock_stop',
            'failure':stop,'requests':client.records,'safe_slot_outcomes':results,
            'network_requests':client.n,'http_body_bytes':client.bytes,'http_body_cap_bytes':TOTAL_CAP,
            'protocol_sha256':PROTOCOL_SHA,'private_roster_sha256':ROSTER_SHA,'exact_package_identities_in_roster':12,
            'sentinel_census':dict(Counter(x['role'] for x in results)),
            'proposed_new_changed_or_stable_cutoff_pairs':0,
            'can_proceed_to_separately_approved_source_roster':success,
            'raw_objects_written':0,'private_package_fields_requested':0,
            'distribution_bytes_opened':0,'packages_installed_or_executed':0}
    raw=pack(report)
    with TemporaryDirectory(dir=a.output.parent,prefix='.e293-') as t:
        dest=Path(t)/'scout.json'
        dest.write_bytes(raw)
        dest.chmod(0o600)
        need(not a.output.exists(),'fresh output path changed')
        dest.rename(a.output)
    print(pack({'status':report['status'],'failure':stop,'safe_sha256':digest(raw),'requests':client.n,
                'sentinels_completed':len(results)}).decode(),end='')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--roster',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())


if __name__=='__main__':
    main()
