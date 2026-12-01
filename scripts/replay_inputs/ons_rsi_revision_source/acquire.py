"""Acquire the exact official E175 roster in metadata and closed-file stages."""
from argparse import ArgumentParser
import calendar
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / 'receipts'
PLAN = json.loads((ROOT / 'design.json').read_bytes())
HOST = 'https://www.ons.gov.uk'
DATASET = urlsplit(PLAN['archive']).path.removesuffix('/current')
NATIVE_PATH = re.compile(re.escape(DATASET) + r'/current/previous/v([1-9][0-9]*)/drsi\.(csv|xlsx)', re.I)


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(blob):
    return sha256(blob).hexdigest()


def load(filename):
    return json.loads((ROOT / filename).read_bytes())


def seal(filename, result):
    path = ROOT / filename
    with path.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
    return digest(path.read_bytes())


def check_pins(receipt, key='source_sha256'):
    pins = load(receipt)[key]
    for path, expected in pins.items():
        need(digest((ROOT / path).read_bytes()) == expected, 'locked source changed')
    return pins


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('unlocked publisher redirect')


class Transfer:
    def __init__(self, previous_bytes=0):
        self.total = previous_bytes
        self.request_count = 0
        self.last = None
        self.opener = build_opener(RejectRedirect())

    def get(self, url, dest, cap):
        need(url.startswith(HOST + '/') and not dest.exists(), 'new object outside acquisition scope')
        if self.last is not None:
            sleep(max(0, PLAN['minimum_interval_seconds'] - (monotonic() - self.last)))
        allowance = min(cap, PLAN['transfer_hard_cap_bytes'] - self.total)
        need(allowance > 0, 'cumulative acquisition cap reached')
        request = Request(url, headers={'User-Agent': PLAN['user_agent'], 'Accept-Encoding': 'identity'})
        self.last = monotonic()
        self.request_count += 1
        try:
            response = self.opener.open(request, timeout=PLAN['request_timeout_seconds'])
        except HTTPError as err:
            detail = ' (Retry-After reported; no further requests)' if err.code == 429 else ''
            raise ValueError(f'publisher HTTP {err.code}{detail}') from None
        with response as handle:
            need(handle.status == 200 and handle.geturl() == url, 'publisher changed final object URL')
            need(handle.headers.get('Content-Encoding', 'identity') == 'identity', 'unexpected content encoding')
            size = handle.headers.get('Content-Length')
            size = int(size) if size is not None else None
            need(size is None or 0 < size <= allowance, 'announced source exceeds remaining budget')
            data = handle.read(allowance)
            self.total += len(data)
            need(0 < len(data) and ((size is None and len(data) < allowance) or size == len(data)),
                 'incomplete source or budget cap reached without length attestation')
        with dest.open('xb') as stream:
            stream.write(data)
        return data, {'url': url, 'path': str(dest.relative_to(ROOT)), 'bytes': len(data), 'sha256': digest(data)}


def parse_native_link(href):
    target = urlsplit(urljoin(HOST, href))
    args = parse_qs(target.query)
    if target.scheme != 'https' or target.netloc != 'www.ons.gov.uk' or target.path != '/file' or set(args) != {'uri'}:
        return None
    if len(args['uri']) != 1 or target.fragment:
        return None
    found = NATIVE_PATH.fullmatch(args['uri'][0])
    return (int(found[1]), found[2].lower()) if found else None


def parse_archive(raw):
    archive = BeautifulSoup(raw, 'html.parser')
    tables = [table for table in archive.select('table') if any('Date superseded' in tag.get_text(' ', strip=True) for tag in table.select('th'))]
    need(len(tables) == 1, 'ambiguous publisher archive table')
    timeline = []
    for tr in tables[0].select('tr'):
        columns = tr.select('td')
        if len(columns) != 3:
            continue
        label = columns[-1].get_text(' ', strip=True)
        stamp = datetime.strptime(label, '%d %B %Y %H:%M')
        links = {}
        for anchor in columns[0].select('a[href]'):
            parsed = parse_native_link(anchor['href'])
            if parsed:
                version, kind = parsed
                need(kind not in links, 'duplicate CSV or XLSX archive object')
                links[kind] = {'version': version, 'url': urljoin(HOST, anchor['href']), 'advertised': anchor.get_text(' ', strip=True)}
        timeline.append((stamp, columns[1].get_text(' ', strip=True), links))
    need(len(timeline) > 8, 'publisher archive has insufficient history')
    return timeline


def day_display(day):
    d = date.fromisoformat(day)
    return f'{d.day} {calendar.month_name[d.month]} {d.year}'


def publication_name(ref):
    d = date.fromisoformat(ref + '-01')
    return f'{calendar.month_name[d.month]} {d.year}'


def check_page(raw, edition, kind):
    birth, ref, superseded = edition
    soup = BeautifulSoup(raw, 'html.parser')
    heading = soup.select_one('h1')
    suffix = publication_name(ref) + (' time series' if kind == 'timeseries' else '')
    need(heading and heading.get_text(' ', strip=True).casefold().endswith(suffix.casefold()),
         'published reference period differs')
    text = re.sub(r'\s+', ' ', soup.get_text(' ', strip=True))
    need(re.search(r'Released:\s*' + re.escape(day_display(birth)) + r'\s+0?7:00\s*am\b', text, re.I),
         'published exact release time differs')
    need(re.search(r'Next release:\s*' + re.escape(day_display(superseded)) + r'\b', text, re.I),
         'published next release differs')
    stamped = soup.select_one('[data-gtm-release-status]')
    if stamped is not None:
        need(stamped.get('data-gtm-release-status') == 'published'
             and stamped.get('data-gtm-release-date') == birth.replace('-', '/')
             and stamped.get('data-gtm-release-time') == PLAN['publisher_time_local'], 'structured release clock differs')
    expected = DATASET if kind == 'timeseries' else PLAN['bulletin_path'] + publication_name(ref).replace(' ', '').lower()
    hrefs = {urlsplit(urljoin(HOST, a['href'])).path.rstrip('/') for a in soup.select('a[href]')}
    need(expected in hrefs, 'publisher entry does not bind expected dataset or dated bulletin')
    return stamped is not None


def confirm_metadata():
    check_pins('receipts/panel-lock.json')
    source = ROOT / 'publisher-metadata-private'
    source.mkdir(mode=0o700)
    recovery = load('receipts/metadata-transport-recovery.json')
    failed = ROOT / 'receipts/metadata-archive-cap-attempt.json'
    need(digest(failed.read_bytes()) == recovery['first_capped_attempt_sha256'], 'first metadata attempt changed')
    api = Transfer(recovery['previous_response_body_bytes'])
    completed = []
    try:
        raw, archive = api.get(PLAN['archive'], source / 'archive.html', recovery['archive_metadata_object_cap_bytes'])
        completed.append(archive)
        rows = parse_archive(raw)
        records = []
        indices = {}
        for i, (stamp, _, _) in enumerate(rows):
            indices.setdefault(stamp.date().isoformat(), []).append(i)
        for block in PLAN['blocks']:
            for edition in block['editions']:
                birth, ref, superseded = edition
                born, = indices[birth]
                closed, = indices[superseded]
                reach = rows[closed]
                before = rows[born]
                need(closed + 1 == born and all(item[1] == 'Scheduled update/revision' for item in (reach, before))
                     and all(item[0].strftime('%H:%M') == PLAN['publisher_time_local'] for item in (reach, before)),
                     'archive issue/supersession observation is not consecutive scheduled coverage')
                formats = set(PLAN['types'])
                need(set(reach[2]) == set(before[2]) == formats, 'closed native format link is missing')
                version, = {variant['version'] for variant in reach[2].values()}
                need({variant['version'] for variant in before[2].values()} == {version - 1}, 'archive version ordering differs')
                published = before[0].replace(tzinfo=ZoneInfo(PLAN['timezone']))
                record = {'block': block['name'], 'reference_through': ref, 'declared_release_day': birth,
                          'published_local': published.isoformat(), 'published_utc': published.astimezone(timezone.utc).isoformat(),
                          'superseded_day': superseded, 'version': version, 'native_objects': reach[2], 'release_entries': {}}
                slug = publication_name(ref).replace(' ', '').lower()
                for kind in ('timeseries', 'general'):
                    url = PLAN['release_root'] + slug + ('timeseries' if kind == 'timeseries' else '')
                    raw, provenance = api.get(url, source / f'{kind}-{birth}.html', PLAN['metadata_object_cap_bytes'])
                    completed.append(provenance)
                    provenance['machine_readable_stamp_agrees_if_present'] = check_page(raw, edition, kind)
                    record['release_entries'][kind] = provenance
                records.append(record)
        need(len(records) == 8 and len({item['version'] for item in records}) == 8, 'metadata coverage differs')
    except Exception as err:
        seal('receipts/metadata-stop.json', {'stage': 'publisher_metadata', 'type': type(err).__name__,
             'reason': str(err), 'requests': api.request_count, 'bytes': api.total,
             'completed_object_count': len(completed), 'native_opened': False})
        raise
    receipt = {'status': 'metadata_admitted', 'native_opened': False, 'metadata_bytes': api.total,
               'publisher_requests': api.request_count, 'archive': archive, 'records': records,
               'prior_truncated_body_bytes_counted': recovery['previous_response_body_bytes']}
    print('Metadata seal', seal('receipts/metadata-qualification.json', receipt), len(records), api.total)


def acquire_files():
    check_pins('receipts/pre-native-lock.json')
    metadata = load('receipts/metadata-qualification.json')
    need(metadata['status'] == 'metadata_admitted' and not metadata['native_opened'], 'metadata gate closed')
    private = ROOT / 'native-private'
    private.mkdir(mode=0o700)
    anticipated = [metadata['archive'], *(record for row in metadata['records'] for record in row['release_entries'].values())]
    for obj in anticipated:
        data = (ROOT / obj['path']).read_bytes()
        need(len(data) == obj['bytes'] and digest(data) == obj['sha256'], 'publisher metadata custody differs')
    api = Transfer(metadata['metadata_bytes'])
    records = []
    try:
        for edition in metadata['records']:
            for kind, obj in edition['native_objects'].items():
                need(parse_native_link(obj['url']) == (edition['version'], kind), 'native route is not the sealed closed version')
                exact, provenance = api.get(obj['url'], private / f"v{edition['version']}.{kind}", PLAN['native_object_cap_bytes'])
                if kind == 'xlsx':
                    need(exact.startswith(b'PK\x03\x04'), 'invalid XLSX signature')
                else:
                    need(exact.removeprefix(b'\xef\xbb\xbf').startswith((b'"Title"', b'Title,')), 'invalid CSV signature')
                records.append({**provenance, 'format': kind, 'version': edition['version']})
        need(len(records) == 16, 'native object coverage differs')
    except Exception as err:
        seal('receipts/native-stop.json', {'stage': 'archived_download', 'type': type(err).__name__,
             'reason': str(err), 'total_bytes': api.total, 'native_requests': api.request_count,
             'completed_objects': records})
        raise
    receipt = {'status': 'native_bytes_captured', 'metadata_bytes': metadata['metadata_bytes'],
               'native_bytes': api.total - metadata['metadata_bytes'], 'combined_bytes': api.total,
               'pre_native_lock_sha256': digest((RECEIPTS / 'pre-native-lock.json').read_bytes()), 'objects': records}
    print('Native seal', seal('receipts/native-capture.json', receipt), len(records), api.total)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('metadata', 'native'))
    args = parser.parse_args()
    (confirm_metadata if args.stage == 'metadata' else acquire_files)()
