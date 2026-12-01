"""Fetch only allowlisted BLS documentation, calendars and non-value dictionaries."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
FILENAME = re.compile(r'/news\.release/archives/empsit_(\d\d)(\d\d)(\d{4})\.htm$',re.I)
DATE_TITLE = re.compile(r'^([A-Z][a-z]+)\s+(20\d{2})\s+Employment Situation$',re.I)
SCHEDULE_TITLE = re.compile(r'^Employment Situation for ([A-Z][a-z]+)\s+(20\d{2})$',re.I)


def jsonfile(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2, ensure_ascii=False)
        out.write('\n')
    path.chmod(0o600)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def transcribe_html(name, content):
    soup = BeautifulSoup(content, 'html.parser')
    if name == 'published_notice_index':
        matches = []
        for anchor in soup.select('a[href]'):
            title = DATE_TITLE.fullmatch(' '.join(anchor.get_text(' ', strip=True).split()))
            route = FILENAME.search(urlsplit(anchor['href']).path)
            if title and route and title[2] in ('2023','2025'):
                matches.append({'reference_month_word':title[1], 'reference_year':title[2],
                                'release_day':f'{route[3]}-{route[1]}-{route[2]}','href':anchor['href']})
        return matches
    if name.startswith('schedule_'):
        matches = []
        for row in soup.select('tr'):
            cells = [' '.join(x.get_text(' ', strip=True).split()) for x in row.find_all('td',recursive=False)]
            if len(cells) == 3:
                title = SCHEDULE_TITLE.fullmatch(cells[2])
                if title:
                    matches.append({'reference_month_word':title[1], 'reference_year':title[2],
                                    'calendar_calendar_label':cells[0],'clock_et':cells[1]})
        return matches
    if name == 'vintage_files_landing' or name == 'vintage_landing':
        core = soup.select_one('#bodytext') or soup.select_one('main') or soup
        all_links = {a['href'] for a in core.select('a[href]')}
        links = sorted(link for link in all_links if re.search(r'(cesvin|\.(zip|csv|sha256|sha512|md5)$)',link,re.I))
        headings = [x.get_text(' ',strip=True) for x in core.find_all(('h1','h2','h3','h4'))]
        return {'vintage_advertised_links_metadata_only':links,'headings':headings,
                'has_3_digit_text':bool(re.search(r'3-digit',core.get_text(' ',strip=True),re.I)),
                'has_nsa_text':bool(re.search(r'not seasonally adjusted',core.get_text(' ',strip=True),re.I))}
    return {'title':soup.title.get_text(' ',strip=True) if soup.title else None}


def capture(output):
    plan = jsonfile(HERE/'metadata-plan.json')
    extend = jsonfile(HERE/'documented-route-extension.json')
    archive = plan['licensed_routes']['restricted_native_archive_href_already_403']
    routes = {**plan['licensed_routes'], **extend['urls']}
    names = ('published_notice_index','schedule_2023','schedule_2025','vintage_landing','vintage_files_landing',
             'flat_file_metadata_docs','flat_file_industry_metadata','flat_file_series_metadata')
    opener = build_opener(NoRedirect())
    cap = plan['caps']
    total, history = 0, []
    stopped_hosts, projected, elapsed_begin = set(), {}, None
    output.mkdir(mode=0o700)
    for name in names:
        href = routes[name]
        parsed = urlsplit(href)
        assert parsed.scheme == 'https' and parsed.hostname in ('www.bls.gov','download.bls.gov')
        assert not parsed.query and href != archive and not re.search(r'\.(?:csv|zip|pdf|xlsx?|gz)$',parsed.path,re.I)
        if parsed.hostname in stopped_hosts:
            history.append({'key':name,'url':href,'opened':False,'status':'host rate limited'})
            continue
        assert len(history) < cap['official_metadata_requests']
        if elapsed_begin is not None:
            sleep(max(0,cap['minimum_request_spacing_seconds']-(monotonic()-elapsed_begin)))
        elapsed_begin=monotonic()
        info={'key':name,'url':href,'opened':True,'body_bytes':0}
        history.append(info)
        req=Request(href,headers={'User-Agent':'KAM research metadata audit (+https://github.com/Jibby2k1/KAM)',
                                  'Accept-Encoding':'identity','Accept':'text/html, text/plain'})
        try:
            with opener.open(req,timeout=cap['timeout_seconds']) as f:
                info['status']=f.status
                assert f.status==200 and f.geturl()==href
                allowance=min(cap['per_metadata_response_max_bytes'], cap['total_raw_metadata_bytes']-total)
                announced=f.headers.get('Content-Length')
                plain=name.startswith('flat_file')
                ctype=f.headers.get_content_type()
                assert ctype in (('text/plain','application/octet-stream') if plain else ('text/html',))
                assert f.headers.get('Content-Encoding','identity')=='identity'
                if announced and int(announced)>allowance:
                    info['stop_reason']='content length exceeds registered cap'
                    info['advertised_bytes']=int(announced)
                    continue
                content=f.read(allowance)
                total+=len(content)
                info['body_bytes']=len(content)
                if not content or (len(content)!=int(announced) if announced else len(content)==allowance):
                    info['stop_reason']='unexpected length or cap reached'
                    continue
                info['body_sha256']=sha256(content).hexdigest()
                if plain:
                    if name.endswith('industry_metadata'):
                        data=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig')),delimiter='\t'))
                        assert data and {'industry_code','naics_code','industry_name','publishing_status'} <= set(data[0])
                    if name.endswith('series_metadata'):
                        text=content.decode('utf-8-sig')
                        assert {'series_id','industry_code','data_type_code','seasonal'} <= set(text.splitlines()[0].split())
                    (output/name).write_bytes(content)
                else:
                    projected[name]=transcribe_html(name,content)
        except HTTPError as err:
            info['status']=err.code
            if err.code==429 or 'Retry-After' in err.headers:
                stopped_hosts.add(parsed.hostname)
        except (URLError,TimeoutError,AssertionError,UnicodeError) as err:
            info['stop_reason']='metadata transport failed: ' + str(err)
    write(output/'metadata-projection.json',{'routes':history,'acquired_raw_payload_bytes':total,
          'plain_current_metadata_dictionaries_only':True,'numeric_vintage_observation_requests':0,
          'prior_restricted_archive_rerequests':0,'projection':projected})
    print('Metadata routes checked:',len(history),'bytes:',total)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    capture(p.parse_args().out)
