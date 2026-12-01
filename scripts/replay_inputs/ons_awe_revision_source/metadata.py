"""Bounded official ONS chronology and search-metadata scout. Never open observation routes."""
from argparse import ArgumentParser
import calendar
from collections import Counter
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(x):
    return sha256(x).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


def save(path, value):
    with path.open('x') as stream:
        stream.write(canonical(value))


def load(name):
    return json.loads((HERE / name).read_bytes())


class DenyRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, status, msg, headers, newurl):
        return None


class Transfer:
    def __init__(self, cfg, transport):
        self.cfg = cfg
        self.transport = transport
        self.history = []
        self.total = 0
        self.last = None
        self.opener = build_opener(DenyRedirect())
        self.blocked = False

    def allowed(self, url, kind):
        path = urlsplit(url)
        need(path.scheme == 'https' and not path.fragment and path.username is None, 'metadata route scheme')
        if kind == 'search':
            query = parse_qs(path.query)
            need(path.netloc == urlsplit(self.transport['search_authority']).netloc and
                 path.path == self.transport['search_path'] and
                 set(query) == {'q','dataset_ids','content_type','limit','offset'} and
                 query['q'][0] in self.transport['search_queries_exact_order'] and
                 query['dataset_ids'] == [self.transport['search_dataset_ids']] and
                 query['content_type'] == [self.transport['search_content_type']] and
                 query['limit'] == [str(self.transport['search_page_size'])] and
                 len(query['offset']) == 1 and query['offset'][0].isdigit(), 'unlocked search route')
        else:
            p = path.path.lower()
            need(path.netloc == urlsplit(self.cfg['authority']).netloc and not path.query and
                 (p in (self.cfg['emp_archive_path'], self.cfg['earn03_archive_path']) or
                  any(re.fullmatch(re.escape(prefix) + r'[a-z]+(?:20[0-9]{2})', p)
                      for prefix in (self.cfg['awe_bulletin_path'], self.cfg['release_path']))),
                 'unlocked HTML route')

    def get(self, url, kind, redirects=0):
        self.allowed(url, kind)
        need(not self.blocked and len(self.history) < self.cfg['maximum_metadata_requests'], 'metadata request limit')
        if self.last is not None:
            sleep(max(0, self.cfg['minimum_seconds_between_requests'] - (monotonic() - self.last)))
        cap = min(self.cfg['total_metadata_byte_cap'] - self.total, self.cfg['per_metadata_page_byte_cap'])
        need(cap > 0, 'metadata payload byte limit')
        self.last = monotonic()
        request = Request(url, headers={'User-Agent': 'KAM research metadata validation (+https://github.com/Jibby2k1/KAM)',
                        'Accept-Encoding': 'identity', 'Accept': 'application/json' if kind == 'search' else 'text/html'})
        history = {'url': url, 'kind': kind, 'bytes': 0}
        self.history.append(history)
        try:
            response = self.opener.open(request, timeout=self.cfg['http_timeout_seconds'])
        except HTTPError as err:
            history['status'] = err.code
            if err.code in (301, 302, 307, 308) and redirects < self.transport['same_host_case_only_redirects']:
                candidate = urljoin(url, err.headers.get('Location', ''))
                need(candidate.lower() == url.lower() and candidate != url, 'redirect outside exact route casing')
                return self.get(candidate, kind, redirects + 1)
            self.blocked = err.code in (401, 403, 429) or bool(err.headers.get('Retry-After'))
            raise ValueError(f'HTTP {err.code} {kind} metadata') from None
        except URLError as err:
            history['status'] = 'network-error'
            self.blocked = True
            raise ValueError(f'network access for {kind} metadata failed: {err.reason}') from None
        with response as handle:
            history['status'] = handle.status
            mime = handle.headers.get_content_type()
            need(handle.status == 200 and mime == ('application/json' if kind == 'search' else 'text/html') and
                 handle.headers.get('Content-Encoding', 'identity') == 'identity', 'unexpected metadata response')
            announced = handle.headers.get('Content-Length')
            need(announced is None or 0 < int(announced) <= cap, 'announced source beyond registered metadata cap')
            source = handle.read(cap)
            self.total += len(source)
            history.update(bytes=len(source), sha256=digest(source), mime=mime)
            need(0 < len(source) < cap if announced is None else len(source) == int(announced), 'incomplete metadata payload')
        return source


def normalized(text):
    return ' '.join(text.replace('\u00a0', ' ').split())


def slug(iso):
    d = date.fromisoformat(iso)
    return calendar.month_name[d.month].lower() + str(d.year)


def english(iso):
    d = date.fromisoformat(iso)
    return f'{d.day} {calendar.month_name[d.month]} {d.year}'


def soup(raw):
    return BeautifulSoup(raw, 'html.parser')


def parse_archive(raw, cfg, dataset):
    expected_path = cfg[dataset + '_archive_path'].removesuffix('/current')
    doc = soup(raw)
    matches = [t for t in doc.select('table') if 'Date superseded' in t.get_text(' ', strip=True)]
    need(len(matches) == 1, 'unique ONS superseded-version table absent')
    out = []
    for entry in matches[0].select('tr'):
        cells = entry.find_all('td', recursive=False)
        if len(cells) != 3:
            continue
        label = normalized(cells[-1].get_text(' ', strip=True))
        match = re.fullmatch(r'(\d{1,2} [A-Za-z]+ \d{4})(?: (\d{2}:\d{2}))?', label)
        need(match, 'unknown archive supersession clock')
        dt = datetime.strptime(match[1], '%d %B %Y').date().isoformat()
        links = {}
        for item in cells[0].select('a[href]'):
            route = urlsplit(urljoin(cfg['authority'], item['href']))
            uri = parse_qs(route.query).get('uri', [])
            if route.path != '/file' or route.netloc != urlsplit(cfg['authority']).netloc or len(uri) != 1:
                continue
            pattern = re.fullmatch(re.escape(expected_path) + r'/previous/v([0-9]+)/([-a-z0-9_]+)\.(csv|xls|xlsx|csdb|txt)',
                                   uri[0], re.I)
            if not pattern:
                continue
            version, _, ext = pattern.groups()
            need(ext not in links, 'duplicate file format in archive row')
            links[ext] = {'version': int(version), 'advertised': item.get_text(' ', strip=True), 'uri_path': uri[0]}
        reason = normalized(cells[1].get_text(' ', strip=True))
        out.append({'date': dt, 'clock': match[2], 'reason': reason, 'files': links})
    need(len(out) > 10, 'archive chronology insufficient')
    return out


def structured_markers(doc):
    attrs = ('data-gtm-release-status', 'data-gtm-release-date', 'data-gtm-release-time')
    return [{k: str(node.get(k)) for k in attrs if node.get(k) is not None}
            for node in doc.select('[data-gtm-release-status], [data-gtm-release-date], [data-gtm-release-time]')]


def header(doc, footer_label):
    # Restrict to the published main heading and date block. Do not record data paragraphs.
    h = doc.select_one('h1')
    need(h is not None, 'publication heading absent')
    tail = []
    for value in h.next_elements:
        if getattr(value, 'name', None) == footer_label:
            break
        if isinstance(value, str) and value.strip():
            tail.append(value)
    return normalized(h.get_text(' ', strip=True)), normalized(' '.join(tail))


def next_date(text):
    m = re.search(r'Next release:\s*(\d{1,2} [A-Za-z]+ \d{4})', text, re.I)
    return datetime.strptime(m[1], '%d %B %Y').date().isoformat() if m else None


def release(raw, issue, cfg):
    doc = soup(raw)
    title, lead = header(doc, 'h2')
    match = re.search(r'Released:\s*(\d{1,2} [A-Za-z]+ \d{4})\s*(\d{1,2}:\d{2})\s*(am|pm)\b', lead, re.I)
    need(match, 'official release first-public clock absent')
    clock = datetime.strptime(match[2] + match[3].lower(), '%I:%M%p').strftime('%H:%M')
    seen_day = datetime.strptime(match[1], '%d %B %Y').date().isoformat()
    links = sorted({urlsplit(urljoin(cfg['authority'], a['href'])).path for a in doc.select('a[href]')
                    if urlsplit(urljoin(cfg['authority'], a['href'])).path.lower().startswith(cfg['awe_bulletin_path'])})
    markers = structured_markers(doc)
    if markers:
        for stamp in markers:
            date_attestation = stamp.get('data-gtm-release-date', seen_day).replace('/', '-')
            need(date_attestation == seen_day and stamp.get('data-gtm-release-status', 'published') == 'published' and
                 stamp.get('data-gtm-release-time', clock) == clock, 'structured issue clock disagrees')
    need(seen_day == issue and clock == cfg['scheduled_wall_time'], 'unmatched publisher actual issue clock')
    return {'actual_day': seen_day, 'actual_local_time': clock, 'title': title,
            'prospective_successor_day': next_date(lead), 'structured_clock_fields': markers, 'awe_links': links}


def bulletin(raw, issue, cfg):
    doc = soup(raw)
    title, lead = header(doc, 'h2')
    match = re.search(r'Release date:\s*(\d{1,2} [A-Za-z]+ \d{4})',lead,re.I)
    need(match and datetime.strptime(match[1], '%d %B %Y').date().isoformat() == issue,
         'dated AWE bulletin publication disagrees')
    # The Main points heading gives the publication window without accessing observation tables.
    choices = [normalized(x.get_text(' ', strip=True)) for x in doc.find_all(('h2','h3'))
               if re.search('main points', x.get_text(' ', strip=True), re.I)]
    month = '|'.join(calendar.month_name[1:])
    extracted = {f'{m[2]}-{list(calendar.month_name).index(m[1]):02}'
                 for candidate in choices for m in re.finditer(fr'\bto ({month}) (20\d{{2}})\b', candidate)}
    need(len(extracted) == 1, 'dated AWE bulletin latest reference heading unresolved')
    has_earn03 = any(urlsplit(urljoin(cfg['authority'], a['href'])).path.lower() ==
                     cfg['earn03_archive_path'].removesuffix('/current') for a in doc.select('a[href]'))
    return {'title': title, 'publication_day': issue, 'declared_successor_day': next_date(lead),
            'latest_reference_month': extracted.pop(), 'dated_earn03_link': has_earn03}


def top_chronology(archives, publications, cfg):
    result = {}
    for phase, panel in cfg['panels'].items():
        ladder = [panel['predecessor'], *panel['births'], panel['closing_successor']]
        blocks = []
        for i, (latest, ref) in enumerate(ladder):
            links = {}
            for name, rows in archives.items():
                here = [r for r in rows if r['date'] == latest and r['reason'] == 'Scheduled update/revision']
                links[name] = here[0] if len(here) == 1 else None
            actual = publications.get(latest, {})
            scheduled = cfg['scheduled_wall_time']
            local = datetime.fromisoformat(f'{latest}T{scheduled}:00').replace(tzinfo=ZoneInfo(cfg['publisher_zone']))
            row = {'publication_date': latest, 'expected_reference_month': ref, 'local': local.isoformat(),
                   'utc': local.astimezone(timezone.utc).isoformat(), 'archive_boundary': links,
                   'issue_metadata': actual}
            if i + 1 < len(ladder):
                successor = ladder[i + 1][0]
                row['archive_native_version_born_at_this_boundary'] = {}
                for name, records in archives.items():
                    windows = [item for item in records if latest <= item['date'] <= successor]
                    scheduled_windows = sorted((item['date'], item['clock']) for item in windows if
                                               item['reason'] == 'Scheduled update/revision')
                    corrections = [x for x in windows if x['reason'] != 'Scheduled update/revision']
                    row.setdefault('window_non_scheduled_archive_rows', {})[name] = corrections
                    closed = [item for item in windows if item['date'] == successor and item['reason'] == 'Scheduled update/revision']
                    consecutive = [x[0] for x in scheduled_windows] == [latest, successor]
                    row['archive_native_version_born_at_this_boundary'][name] = closed[0]['files'] if consecutive else {}
            blocks.append(row)
        result[phase] = blocks
    return result


def catalog(transfer, cfg, transport):
    result = []
    for text in transport['search_queries_exact_order']:
        offset = 0
        count = None
        indexes = []
        limit = transport['search_page_size']
        while count is None or offset < count:
            query = urlencode({'q': text, 'content_type': 'timeseries', 'dataset_ids': transport['search_dataset_ids'],
                               'limit': limit, 'offset': offset})
            endpoint = transport['search_authority'] + transport['search_path'] + '?' + query
            document = json.loads(transfer.get(endpoint, 'search'))
            need(isinstance(document.get('items'), list) and type(document.get('count')) is int, 'unknown Search metadata envelope')
            if count is None:
                count = document['count']
            need(count == document['count'] and len(document['items']) == min(limit, count - offset),
                 'non-exhaustive Search metadata page')
            for item in document['items']:
                need(not {'observations','months','quarters','years','values','value'}.intersection(item),
                     'unexpected candidate observation fields')
                indexes.append({k: item.get(k) for k in ('title','dataset_id','cdid','uri','type','edition','release_date')})
            offset += len(document['items'])
        result.append({'query': text, 'count': count, 'metadata_candidates': indexes})
    return result


def run(output, discovery_only):
    cfg = load('metadata-plan.json')
    transport = load('metadata-transport.json')
    transfer = Transfer(cfg, transport)
    errors = {}
    archives, publications, index = {}, {}, []
    def read_stage(name, action):
        try:
            return action()
        except (ValueError, TypeError) as err:
            errors[name] = str(err)
            return None
    if discovery_only:
        query = urlencode({'q':'AWE', 'content_type':'timeseries', 'dataset_ids':'EMP',
                           'limit':transport['search_page_size'], 'offset':0})
        endpoint = transport['search_authority'] + transport['search_path'] + '?' + query
        body = read_stage('single-index-probe', lambda: json.loads(transfer.get(endpoint, 'search')))
        if body is not None:
            index = {'count': body.get('count'), 'items': len(body.get('items',[])),
                     'item_fields': sorted({k for item in body.get('items',[]) for k in item}),
                     'item_dataset_count': Counter(str(item.get('dataset_id')) for item in body.get('items', [])),
                     'first_title_prefixes': sorted({item.get('title','').split(':')[0] for item in body.get('items',[])})}
    else:
        for name in ('emp','earn03'):
            raw = read_stage(name, lambda: transfer.get(cfg['authority']+cfg[name+'_archive_path'], 'archive'))
            if raw is not None:
                parsed = read_stage(name+'-parser', lambda: parse_archive(raw, cfg, name))
                if parsed is not None:
                    archives[name] = parsed
        for panel in cfg['panels'].values():
            for day, ref in (panel['predecessor'], *panel['births'], panel['closing_successor']):
                if transfer.blocked:
                    break
                page = cfg['authority'] + cfg['release_path'] + slug(day)
                own = read_stage('release-'+day, lambda: release(transfer.get(page, 'release'), day, cfg))
                paired_link = next((p for p in (own or {}).get('awe_links', []) if p.lower().endswith('/'+slug(day))), None)
                dated = cfg['authority'] + (paired_link or (cfg['awe_bulletin_path'] + slug(day)))
                issue = read_stage('bulletin-'+day, lambda: bulletin(transfer.get(dated, 'bulletin'),day,cfg))
                publications[day] = {'official_release_url': page, 'official_bulletin_url': dated,
                                     'general_release': own, 'awe_bulletin': issue}
        if not transfer.blocked:
            index = read_stage('documented-search-api', lambda: catalog(transfer, cfg, transport))
    result = {'transport_request_count': len(transfer.history), 'transport_bytes': transfer.total,
              'transport_history': transfer.history, 'native_observation_routes_opened': 0,
              'discovery_only': discovery_only, 'errors': errors, 'index_metadata': index,
              'scoped_chronology': top_chronology(archives, publications, cfg) if not discovery_only else {},
              'design_sha256': digest((HERE / 'metadata-plan.json').read_bytes())}
    save(output, result)
    print('E178 captured metadata responses:', len(transfer.history), 'bytes:', transfer.total, 'errors:', len(errors))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--index-probe', action='store_true')
    args = parser.parse_args()
    run(args.output, args.index_probe)
