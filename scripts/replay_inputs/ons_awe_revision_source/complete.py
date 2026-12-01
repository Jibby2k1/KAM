"""Use the final two registered requests for exact EMP metadata only."""
from argparse import ArgumentParser
import json
from pathlib import Path
from urllib.parse import urlencode

from metadata import HERE, Transfer, digest, load, need, normalized, save, soup


def run(output):
    cfg, transport, final = map(load, ('metadata-plan.json', 'metadata-transport.json', 'metadata-completion.json'))
    prior_bytes = (HERE / 'captured-metadata-v1.json').read_bytes()
    need(digest(prior_bytes) == final['prior_capture_sha256'], 'previous metadata capture changed')
    prior = json.loads(prior_bytes)
    need(prior['transport_request_count'] == 40, 'remaining cap or replay state differs')
    transport['search_page_size'] = final['single_page_limit']
    received = Transfer(cfg, transport)
    received.history = list(prior['transport_history'])
    received.total = prior['transport_bytes']
    errors = {}
    titles = []
    count = None
    archive = {}
    query = urlencode({'q':final['same_q'], 'content_type':'timeseries', 'dataset_ids':'EMP',
                       'limit':transport['search_page_size'], 'offset':0})
    try:
        request = transport['search_authority'] + transport['search_path'] + '?' + query
        body = json.loads(received.get(request, 'search'))
        count = body['count']
        need(len(body['items']) == count <= transport['search_page_size'], 'single query response incomplete')
        for item in body['items']:
            need(not {'observations','months','quarters','years','values','value'}.intersection(item),
                 'unexpected candidate observation fields')
            titles.append({k:item.get(k) for k in ('title','cdid','dataset_id','uri','type','edition','release_date')})
    except (ValueError, KeyError, TypeError) as err:
        errors['single-search'] = str(err)
    if not received.blocked:
        try:
            raw = received.get(cfg['authority'] + cfg['emp_archive_path'], 'archive')
            doc = soup(raw)
            old = next(r['sha256'] for r in prior['transport_history'] if r['url'].endswith(cfg['emp_archive_path']))
            same_archive_sha = digest(raw) == old
            need(same_archive_sha, 'EMP archive metadata changed between captures')
            timeline = [t for t in doc.select('table') if 'Date superseded' in t.get_text(' ', strip=True)]
            need(len(timeline) == 1, 'unresolved EMP archive metadata')
            wanted = {x['publication_date'] for phase in prior['scoped_chronology'].values() for x in phase}
            from datetime import datetime
            for row in timeline[0].find_all('tr'):
                cf = row.find_all('td', recursive=False)
                if len(cf) != 3:
                    continue
                label = normalized(cf[-1].get_text(' ', strip=True))
                d = datetime.strptime(label, '%d %B %Y %H:%M').date().isoformat()
                if d in wanted:
                    archive.setdefault(d, []).append({'supersession_label':label,
                        'type':normalized(cf[1].get_text(' ',strip=True)),
                        'advertised_links':[{'href':a['href'],'label':a.get_text(' ',strip=True)}
                                            for a in cf[0].select('a[href]')]})
            need(set(archive) == wanted, 'selected archive metadata boundaries incomplete')
        except (ValueError, KeyError, TypeError, StopIteration) as err:
            errors['exact-archive-links'] = str(err)
    out = {'prior_capture_sha256':final['prior_capture_sha256'], 'search_advertised_count':count,
           'search_projected_titles':titles, 'archive_metadata_links':archive, 'errors':errors,
           'native_observation_routes_opened':0, 'prior_requests':prior['transport_request_count'],
           'total_requests':len(received.history), 'total_bytes':received.total,
           'additional_transport_history':received.history[prior['transport_request_count']:]}
    save(output,out)
    print('E178 final metadata requests:', out['total_requests'], 'bytes:', out['total_bytes'], 'errors:', len(errors))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
