"""Bind exact dual CRAN metadata snapshots for the predeclared recommended package roster."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import signal
import sys
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.request import HTTPRedirectHandler,ProxyHandler,Request,build_opener

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'e299'))
from action_census_e299 import NAME,version_num

STUDY='kam-e302-cran-retained-roster-clock-qualification-v1'
PROTOCOL='ca8852bc347f0dffd4ddb6eb789954f721bd13f817c2654ac7229c5989b3ce16'
ROSTER='6e3659df1ffe773a286e55f2b251ea9fc8c494c095d0b9e03878f62e99f20229'
PREVIOUS='1d34b283e61e886ce531948f0204a2b98859ee31d071677522244018a8e57a6a'
E299='7dabc17d59e6f1be8ee2bc50e32abff3f4e093f47531795e44bab602c54a62a6'
HOST='https://cran.r-project.org'
CAPS={'description':64<<10,'archive_listing':192<<10}
MIME={'description':{'text/plain','text/x-dcf','application/octet-stream'},'archive_listing':{'text/html'}}
TOTAL_CAP=8<<20
MAX_CALLS=60
MAX_SECONDS=240
FAMILIES_MINIMUM=4
ROLES=('development','held')
FIELD_BYTES={b'Package',b'Version',b'Repository',b'Date/Publication'}
ISSUER_ROSTER='https://cran.r-project.org/doc/FAQ/R-FAQ.html#Add_002don-packages-from-CRAN'
AGENT='KAM-CRAN-Retained-Source/1.0 (+https://github.com/Jibby2k1/KAM)'


class Stop(ValueError):
    """No more official reads after a transport stop."""


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def require(ok,reason):
    if not ok:
        raise Stop(reason)


def pin(raw):
    return sha256(raw).hexdigest()


def pack(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode()


def checked(path,digest,cap=65536):
    raw=path.read_bytes()
    need(0<len(raw)<=cap and pin(raw)==digest,'fixed source authority receipt changed')
    return raw


def checked_directory(path):
    need(path.is_dir() and not path.is_symlink() and path.stat().st_mode&0o077==0,'owner-only source boundary required')


def key(domain,*fields):
    return pin(pack([STUDY,domain,*fields]))


def roster(current,previous):
    src=json.loads(checked(current,ROSTER))
    old=json.loads(checked(previous,PREVIOUS))
    families=src['families']
    names=[pkg for group in families.values() for pkg in group]
    prior=old['development']+old['held']
    need(src['study']==STUDY and src['issuer_roster']==ISSUER_ROSTER and
         len(families)==8 and len(names)==len({p.casefold() for p in names})==15 and all(NAME.fullmatch(p) for p in names) and
         len(prior)==len({p.casefold() for p in prior})==12 and not ({p.casefold() for p in names}&{p.casefold() for p in prior}),
         'official roster and previous private reservations differ')
    ranked=sorted(families,key=lambda f:(key(src['role_domain'],f),f))
    return {role:{family:families[family] for family in group}
            for role,group in zip(ROLES,(ranked[:4],ranked[4:]),strict=True)}


def version_identity(name):
    return type(name) is str and version_num(name) is not None


def parse_dcf(raw,name):
    projected={}
    for row in raw.splitlines():
        if not row or row[:1] in (b' ',b'\t'):
            continue
        field,sep,value=row.partition(b':')
        if not sep or field not in FIELD_BYTES:
            continue
        need(field not in projected,'duplicate projected current DCF field')
        projected[field]=value.strip().decode('ascii')
    ver=projected.get(b'Version')
    need(projected.get(b'Package')==name and projected.get(b'Repository')=='CRAN' and version_identity(ver),
         'invalid exact current Package Version Repository projection')
    day=projected.get(b'Date/Publication')
    explicit=None
    if day and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} (UTC|GMT)',day):
        try:
            explicit=datetime.fromisoformat(day[:-4]).replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            pass
    return {'current_raw_version':ver,'current_explicit_dcf_utc':explicit}


class Directory(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.heading=None
        self.inside_heading=False
        self.open_tables=0
        self.tables=0
        self.complete_tables=0
        self.all_links=[]
        self.doc_closed=False

    def handle_starttag(self,tag,attrs):
        if tag=='h1':
            need(self.heading is None,'multiple directory headings')
            self.heading=''
            self.inside_heading=True
        elif tag=='table':
            self.tables+=1
            self.open_tables+=1
        elif tag=='a' and self.open_tables:
            href=dict(attrs).get('href','')
            if href.endswith('.tar.gz'):
                self.all_links.append(href)

    def handle_endtag(self,tag):
        if tag=='h1':
            self.inside_heading=False
        elif tag=='table':
            self.open_tables-=1
            self.complete_tables+=1
        elif tag=='html':
            self.doc_closed=True

    def handle_data(self,data):
        if self.inside_heading:
            self.heading+=data


def parse_listing(raw,name):
    page=Directory()
    page.feed(raw.decode('utf-8'))
    page.close()
    need(page.heading is not None and page.heading.strip().rstrip('/')==f'Index of /src/contrib/Archive/{name}' and
         page.open_tables==0 and page.tables==page.complete_tables==1 and page.doc_closed,
         'expected exact complete official directory listing')
    versions=[]
    for link in page.all_links:
        need(link.startswith(name+'_') and '/' not in link,'unexpected retained source filename')
        version=link[len(name)+1:-7]
        need(version_identity(version),'invalid raw retained R version')
        versions.append(version)
    need(bool(versions) and len(versions)==len(set(versions)),'empty listing or repeated retained filename identity')
    return sorted(versions)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def alarm(*_):
    raise TimeoutError('per-metadata request bound elapsed')


def header(h,name):
    vals=h.get_all(name,[])
    require(len(vals)<=1,'duplicate transport metadata header')
    return vals[0] if vals else None


class Client:
    def __init__(self):
        self.start=monotonic()
        self.previous=None
        self.n=0
        self.bytes=0
        self.state=Counter()
        self.client=build_opener(ProxyHandler({}),NoRedirect())

    def get(self,name,mode):
        if self.previous is not None:
            sleep(max(0,1-(monotonic()-self.previous)))
        elapsed=monotonic()-self.start
        require(self.n<MAX_CALLS and elapsed<MAX_SECONDS,'total transport request or elapsed limit')
        url=HOST+(f'/web/packages/{name}/DESCRIPTION' if mode=='description' else f'/src/contrib/Archive/{name}/')
        cap=min(CAPS[mode],TOTAL_CAP-self.bytes)
        require(cap>0,'aggregate metadata byte budget already exhausted')
        self.n+=1
        self.previous=monotonic()
        prior_sig=signal.signal(signal.SIGALRM,alarm)
        deadline=min(10,MAX_SECONDS-elapsed)
        signal.setitimer(signal.ITIMER_REAL,deadline)
        fetch=Request(url,method='GET',headers={'User-Agent':AGENT,'Accept-Encoding':'identity'})
        try:
            with self.client.open(fetch,timeout=deadline) as got:
                self.state[f'{mode}_HTTP{got.status}']+=1
                require(got.status==200 and got.geturl()==url,'unexpected official status or URI')
                seen=got.headers
                origin=header(seen,'Content-Encoding')
                mime=header(seen,'Content-Type')
                declared=header(seen,'Content-Length')
                validator=(header(seen,'ETag'),header(seen,'Last-Modified'),mime)
                require(origin in (None,'identity') and (mime is None or seen.get_content_type() in MIME[mode]),
                        'unexpected media type or transfer content encoding')
                require(declared is None or (declared.isdecimal() and 0<int(declared)<=cap),'advertised response exceeds envelope')
                body=got.read(cap)
                self.bytes+=len(body)
                require(bool(body) and (len(body)==int(declared) if declared is not None else len(body)<cap),
                        'decoded length disagrees or cap prevents exact EOF')
                return body,validator
        except HTTPError as e:
            self.state[f'{mode}_HTTP{e.code}']+=1
            e.close()
            if e.code in (404,410):
                return None
            raise Stop(f'HTTP_{e.code}_transport_stop') from None
        except (URLError,TimeoutError,OSError) as e:
            raise Stop('bounded_official_metadata_transport_failed') from None
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,prior_sig)

    def exact_pair(self,name,mode):
        a=self.get(name,mode)
        if a is None:
            return None
        b=self.get(name,mode)
        require(b is not None and a[1]==b[1] and a[0]==b[0],'repeated official metadata representation changed')
        self.state[f'{mode}_double_agreement']+=1
        return a[0]


def get_one(source,name):
    typed=source.exact_pair(name,'description')
    if typed is None:
        return None,'current_unavailable'
    listed=source.exact_pair(name,'archive_listing')
    if listed is None:
        return None,'archive_listing_unavailable'
    try:
        reading=parse_dcf(typed,name)
        archives=parse_listing(listed,name)
        need(reading['current_raw_version'] not in archives,'current repeats exact archived version')
    except (ValueError,UnicodeError):
        return None,'package_caption_or_membership_projection_ineligible'
    return {**reading,'name':name,'retained_archive_raw_versions':archives,'description_sha256':pin(typed),
            'archive_listing_sha256':pin(listed)},'complete_current_and_archive_membership'


def source_run(a):
    checked(HERE/'PROTOCOL_E302.md',PROTOCOL)
    roles=roster(a.roster,a.prior_roster)
    # Authenticate prior aggregate, without giving any of its values to the roster construction.
    checked(a.action_receipt,E299)
    checked_directory(a.output.parent)
    need(not a.output.exists(),'future membership output must be fresh')
    client=Client()
    candidates={role:[] for role in ROLES}
    picks={role:[] for role in ROLES}
    count={role:Counter() for role in ROLES}
    status=None
    try:
        for role,groups in roles.items():
            for family,names in groups.items():
                in_scope=[]
                for name in names:
                    row,decision=get_one(client,name)
                    count[role][decision]+=1
                    if row:
                        in_scope.append(row)
                if in_scope:
                    picked=min(in_scope,key=lambda p:(key('membership-ready-package',role,family,p['name']),p['name']))
                    candidates[role].extend({**r,'family':key('family-identity',family)} for r in in_scope)
                    picks[role].append({**picked,'family':key('family-identity',family)})
    except Stop as e:
        status=e.args[0]
    qualified=status is None and all(len(picks[k])>=FAMILIES_MINIMUM for k in ROLES)
    transport_batches={k:dict(v) for k,v in count.items()}
    eligible={k:len(picks[k]) for k in ROLES}
    report={'study':STUDY,'status':'retained_membership_qualified' if qualified else 'retained_membership_stop',
            'scope':'official recommended package DCF and current retained archive index','transport_stop':status,
            'prospective_protocol_sha256':PROTOCOL,'roster_commitment_sha256':ROSTER,'previous_roster_commitment_sha256':PREVIOUS,
            'native_action_anchor_aggregate_sha256':E299,'candidate_fixed_roster_packages':15,'reserved_previous_roster_packages':12,
            'fixed_family_counts':{k:len(v) for k,v in roles.items()},'minimum_membership_families_per_role':FAMILIES_MINIMUM,
            'membership_screens':transport_batches,'complete_membership_families':eligible,
            'network_metadata_gets':client.n,'get_gate_census':dict(client.state),'metadata_response_bytes':client.bytes,
            'distribution_bytes':0,'action_log_body_reads':0,'published_package_identities_or_versions':0,
            'typed_cutoff_pairs':0,'model_calls':0,'cluster_transfers':0}
    with TemporaryDirectory(dir=a.output.parent,prefix='.e302-membership-') as temp:
        dest=Path(temp)/'stage'
        dest.mkdir(mode=0o700)
        if qualified:
            n=dest/'owner-membership-private.json'
            exact=pack({'study':STUDY,'action_aggregate_sha256':E299,'protocol_sha256':PROTOCOL,
                        'roles':picks,
                        'complete_membership_stream_commitment':key('complete-exact-membership',candidates)})
            n.write_bytes(exact)
            n.chmod(0o600)
            report['private_membership_sha256']=pin(exact)
            report['selected_archive_version_counts']={k:sum(len(r['retained_archive_raw_versions']) for r in rs)
                                                     for k,rs in picks.items()}
            report['selected_current_dcf_with_explicit_clock']={k:sum(r['current_explicit_dcf_utc'] is not None for r in rs)
                                                              for k,rs in picks.items()}
        total=pack(report)
        (dest/'membership-safe.json').write_bytes(total)
        (dest/'membership-safe.json').chmod(0o600)
        need(not a.output.exists(),'fresh output changed')
        dest.rename(a.output)
    print(pack({'status':report['status'],'safe_sha256':pin(total),'metadata_GETs':client.n,
                'complete_membership_families':eligible,'transport_stop':status}).decode(),end='')


def main():
    p=ArgumentParser(description=__doc__)
    for x in ('roster','prior-roster','action-receipt','output'):
        p.add_argument('--'+x,type=Path,required=True)
    source_run(p.parse_args())


if __name__=='__main__':
    main()
