"""Bounded Fed G.17 metadata acquisition. Native resources are HEAD only."""
from argparse import ArgumentParser
import calendar
from datetime import datetime, date
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
META_HEADERS = ('Content-Type','Content-Length','ETag','Last-Modified','Content-Digest','Digest','Accept-Ranges')
ISSUE_ROUTE = re.compile(r'^/releases/g17/(20\d{6})(?:/|$)')
OBSERVATION_LINE = re.compile(rb'^\s*"[A-Z0-9. _-]+"\s+\d{4}\s+(?:-?\d+[.]\d+|NA)', re.M)


def need(x, reason):
    if not x:
        raise ValueError(reason)


def digest(x):
    return sha256(x).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open('x') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')


def tidy(text):
    return ' '.join(text.split())


def ident(day):
    return day.replace('-', '')


def href(base, target):
    return urljoin(base, target)


def date_label(day):
    d = date.fromisoformat(day)
    return f'{calendar.month_name[d.month]} {d.day}'


def html(raw):
    return BeautifulSoup(raw, 'html.parser')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Official:
    def __init__(self, plan):
        self.plan = plan
        self.limits = plan['caps']
        self.publisher = plan['publisher']
        self.host = urlsplit(self.publisher).hostname
        self.session = build_opener(NoRedirect())
        self.bytes = 0
        self.cases = []
        self.previous = None
        self.blocked = False
        self.opened_body = 0

    def request(self, key, url, expected_kind, expected_issue=None, method='GET'):
        p = urlsplit(url)
        need(not self.blocked and len(self.cases) < self.limits['requests'], 'metadata request allowance exhausted')
        need(p.scheme == 'https' and p.hostname == self.host and p.netloc == self.host and
             not (p.query or p.fragment), 'URL is outside publisher route')
        need(method in ('HEAD','GET') and (method == 'HEAD') == (expected_kind == 'native-head'),
             'native bodies are not a GET route')
        if expected_issue:
            f = ISSUE_ROUTE.match(p.path)
            need(f and f[1] == ident(expected_issue), 'expected dated path mismatch')
        if expected_kind == 'catalog':
            need(p.path.endswith('/ipdisk/alltables.htm'), 'not a dated documentation catalog path')
        if expected_kind == 'supplement-dictionary':
            need(p.path.endswith('/ipdisk/g17sup_tab1.txt'), 'not the detailed document dictionary')
        if expected_kind == 'root-catalog':
            need(p.path in self.plan['authority_paths'].values(), 'unregistered catalog URL')
        if self.previous is not None:
            sleep(max(0,self.limits['minimum_seconds_between_requests']-(monotonic()-self.previous)))
        self.previous = monotonic()
        desc = {'name':key,'url':url,'method':method,'bytes_read':0,'expected_kind':expected_kind}
        self.cases.append(desc)
        request = Request(url, method=method, headers={'User-Agent':'KAM research release metadata audit (+https://github.com/Jibby2k1/KAM)',
                      'Accept-Encoding':'identity','Accept':'*/*'})
        try:
            response = self.session.open(request, timeout=self.limits['timeout_seconds'])
        except HTTPError as e:
            desc['status'] = e.code
            self.blocked = e.code in (401,403,429) or bool(e.headers.get('Retry-After'))
            raise ValueError(f'{key} received HTTP {e.code}') from None
        except URLError as e:
            self.blocked = True
            desc['status'] = 'network_error'
            raise ValueError(f'{key} network error {e.reason}') from None
        with response as stream:
            desc['status'] = stream.status
            need(stream.status == 200 and stream.geturl() == url, 'response date or status changed')
            desc['headers'] = {name.lower():stream.headers[name] for name in META_HEADERS if name in stream.headers}
            if method == 'HEAD':
                return dict(desc)
            ctype = stream.headers.get_content_type()
            allowed = ('text/plain','application/octet-stream') if expected_kind == 'supplement-dictionary' else ('text/html',)
            need(ctype in allowed and stream.headers.get('Content-Encoding','identity')=='identity',
                 'response media type is outside metadata scope')
            limit = min(self.limits['per_response_bytes'],self.limits['maximum_total_metadata_bytes']-self.bytes)
            length = stream.headers.get('Content-Length')
            need(limit>0 and (not length or 0<int(length)<=limit), 'metadata request byte cap')
            data = stream.read(limit)
            desc['bytes_read'] = len(data)
            self.bytes += len(data)
            need(0<len(data) and (len(data)==int(length) if length else len(data)<limit), 'metadata response incomplete')
            need(not OBSERVATION_LINE.search(data), 'response resembles a native observations document')
            desc['body_sha256'] = digest(data)
            return data


def archive(official, raw, planned):
    seen = {}
    # One publisher row lacks an opening <tr>; the closing delimiters are intact.
    archive_base = official.publisher + official.plan['authority_paths']['archive']
    for block in re.split(rb'</tr\s*>',raw,flags=re.I):
        columns = html(block).find_all('td')
        if len(columns) < 5:
            continue
        by_cell = [[(tidy(a.get_text(' ',strip=True)),href(archive_base,a['href']))
                    for a in col.select('a[href]')] for col in columns]
        labeled = [pair for col in by_cell for pair in col]
        links = [link for _,link in labeled]
        issue_id = {m[1] for link in links for m in [ISSUE_ROUTE.match(urlsplit(link).path)] if m}
        if len(issue_id)!=1:
            continue
        tag, = issue_id
        if tag not in planned:
            continue
        day = planned[tag]
        need(tidy(columns[0].get_text(' ',strip=True)) == date_label(day), 'publisher daily archive label changed')
        need(day not in seen and len(labeled)==7 and [x[0] for x in labeled[:6]]==['HTML','PDF','ASCII']*2,
             'expected one scheduled monthly issue, supplement and dated archive')
        doc_label, doc = labeled[-1]
        need(doc_label == 'Data and Documentation' and doc.endswith('/ipdisk/alltables.htm'), 'unmatched document route')
        seen[day] = {'monthly_release_links':labeled[:3],'monthly_supplement_links':labeled[3:6],
                     'annual_revision_links_this_day':0,'data_and_documentation':doc}
    need(len(seen)==len(planned),'incomplete release archive path roster')
    return seen


def historical_calendar(raw, planned):
    doc = html(raw)
    expected = set(planned.values())
    text = '\n'.join(pre.get_text() for pre in doc.find_all('pre')) or doc.get_text('\n')
    dates = {}
    for line in text.splitlines():
        m = re.fullmatch(r'\s*([A-Z][a-z]+) (20\d{2})\s+(\d{1,2}-[A-Z][a-z]+-20\d{2})\s*',line)
        if m:
            day = datetime.strptime(m[3],'%d-%B-%Y').date().isoformat()
            if day in expected:
                dates[day] = m[1]+' '+m[2]
    need(set(dates)==expected,'historical calendar missing one or more locked days')
    return dates


def issue_document(official, url, raw, expected_ref, expected_issue):
    doc=html(raw)
    text=tidy(doc.get_text(' ',strip=True))
    m = re.search(r'Data for all tables \(to ([A-Z][a-z]+) (20\d{2})\)',text)
    need(m is not None,'latest reference-month metadata absent')
    latest = date(int(m[2]), list(calendar.month_name).index(m[1]), 1).isoformat()[:7]
    need(latest==expected_ref,'archived data cutoff disagrees with planned latest reference')
    z = re.search(r'Last Update:\s*([A-Z][a-z]+) (\d{1,2}),? (20\d{2})',text)
    need(z and date(int(z[3]),list(calendar.month_name).index(z[1]),int(z[2])).isoformat()==expected_issue,
         'dated archive documentation update disagrees with issue date')
    meta = []
    native = []
    for a in doc.select('a[href]'):
        label = tidy(a.get_text(' ',strip=True))
        link = href(url,a['href'])
        if label.startswith('Tables 1A, 1B, 1C, 1D, and 1E:'):
            meta.append(link)
        if label == 'Seasonally Adjusted and Not Seasonally Adjusted':
            native.append(link)
    need(len(meta)==len(native)==1 and meta[0].endswith('/g17sup_tab1.txt'),'exact dated detailed-document or data hyperlink absent')
    return {'latest_reference_month_attested_by_coverage_label':latest,'issue_date_attested_by_last_update':expected_issue,
        'detailed_industrial_series_documentation_url':meta[0],'official_native_archive_data_link_HEAD_only':native[0],
        'provisional_or_revision_words_present':sorted(set(re.findall(r'\b(?:provisional|preliminary|revised)\b',text,re.I)))}


def capture(output, sample_only, prior):
    plan = read(HERE/'metadata-plan.json')
    route = plan['authority_paths']
    planned = {ident(day):day for phase in plan['issue_paths'].values() for _,day in phase}
    official = Official(plan)
    if prior:
        initial = read(prior/'receipt.json')
        need(len(initial['transport_requests'])==2 and initial['native_value_bodies_opened']==0 and
             all(row['status']==200 and row['expected_kind']=='root-catalog' for row in initial['transport_requests']),
             'prior cache is not the two read-only root catalogs')
        official.cases = initial['transport_requests'].copy()
        official.bytes = initial['metadata_bytes']
    output.mkdir(mode=0o700)
    reports, errors = {}, {}
    archive_routes, dates = {}, {}
    def attempt(key, fn):
        try:
            return fn()
        except (ValueError,TypeError,TimeoutError,IndexError,KeyError) as err:
            errors[key]=str(err)
            return None
    def root(name, filename):
        if not prior:
            return official.request(name,official.publisher+route[name],'root-catalog')
        payload = (prior/filename).read_bytes()
        pins = [record for record in official.cases if record['name']==name]
        need(len(pins)==1 and pins[0]['body_sha256']==digest(payload),'original catalog fingerprint differs')
        return payload

    a = attempt('archive',lambda:root('archive','archive-catalog.html'))
    if a:
        (output/'archive-catalog.html').write_bytes(a)
        archive_routes = attempt('archive-parse',lambda:archive(official,a,planned)) or {}
    c = attempt('calendar',lambda:root('calendar','release-calendar.html'))
    if c:
        (output/'release-calendar.html').write_bytes(c)
        dates = attempt('calendar-parse',lambda:historical_calendar(c,planned)) or {}
    for phase, pairs in plan['issue_paths'].items():
        for ref, day in pairs[:1] if sample_only else pairs:
            if official.blocked or day not in archive_routes:
                break
            docurl = archive_routes[day]['data_and_documentation']
            raw_meta=attempt(day+'-catalog', lambda:official.request(day+'-catalog',docurl,'catalog',day))
            if not raw_meta:
                continue
            (output/(day+'-source-catalog.html')).write_bytes(raw_meta)
            item=attempt(day+'-catalog-parse',lambda:issue_document(official,docurl,raw_meta,ref,day))
            if not item:
                continue
            reports[day]={'phase':phase,**item}
            dictionary=attempt(day+'-schema',lambda:official.request(day+'-schema',item['detailed_industrial_series_documentation_url'],'supplement-dictionary',day))
            if dictionary:
                (output/(day+'-series-metadata.txt')).write_bytes(dictionary)
                reports[day]['detailed_industry_schema_sha256']=digest(dictionary)
            if official.blocked:
                break
            head=attempt(day+'-native-head',lambda:official.request(day+'-native-head',item['official_native_archive_data_link_HEAD_only'],'native-head',day,'HEAD'))
            if head:
                reports[day]['native_bodyless_metadata']=head
    write(output/'receipt.json',{'archive':archive_routes,'historical_calendar':dates,'dated_documentation':reports,
          'transport_requests':official.cases,'metadata_bytes':official.bytes,'native_value_bodies_opened':official.opened_body,
          'sample_only':sample_only,'errors':errors})
    print('E187 metadata requests',len(official.cases),'bytes',official.bytes,'failures',len(errors))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sample-only',action='store_true')
    p.add_argument('--prior',type=Path)
    a=p.parse_args()
    capture(a.out,a.sample_only,a.prior)
