"""Fetch bounded USGS GeoJSON metadata and preserve only typed origin projections."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import json
import os
import re
import socket

HERE = Path(__file__).resolve().parent
PIN = "1f7d71adc7bcd664d68fbfd7d17dd508b203196f6a114fb3af56e06c71c02399"
ID = re.compile(r'^[A-Za-z0-9._-]{1,90}$')
PROPERTIES = ('eventsource', 'eventsourcecode', 'eventtime', 'magnitude', 'magnitude-type', 'latitude',
              'longitude', 'depth', 'review-status', 'magnitude-error', 'horizontal-error',
              'vertical-error', 'magnitude-num-stations-used', 'num-stations-used')


def sha(raw):
    return sha256(raw).hexdigest()


def write(path, payload):
    with path.open('x', encoding='utf-8') as file:
        json.dump(payload, file, sort_keys=True, indent=2, allow_nan=False)
        file.write('\n')


def clock():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Reader:
    def __init__(self, plan):
        self.p = plan
        self.limits = plan['requests']
        self.opener = build_opener(NoRedirects())
        self.count = 0
        self.bytes = 0
        self.last = 0.
        self.receipts = []

    def get(self, parameters, ceiling, slot):
        assert self.count < self.limits['request_manifest_maximum']
        assert self.bytes + ceiling <= self.limits['maximum_total_response_bytes']
        wait = self.limits['minimum_seconds_between_requests'] - (monotonic() - self.last)
        if wait > 0:
            sleep(wait)
        self.last = monotonic()
        self.count += 1
        endpoint = self.p['endpoint']
        assert urlparse(endpoint).hostname == 'earthquake.usgs.gov'
        assert urlparse(endpoint).scheme == 'https'
        request = Request(endpoint + '?' + urlencode(parameters), headers={
            'Accept': 'application/geo+json, application/json', 'Accept-Encoding': 'identity',
            'User-Agent': 'KAMResearch-USGS-metadata-feasibility/1.0'})
        row = {'slot': slot, 'capture_utc': clock(), 'body_bytes': 0}
        body = bytearray()
        try:
            with self.opener.open(request, timeout=self.limits['connect_timeout_seconds']) as response:
                row['http_status'] = response.status
                row['http_date'] = response.headers.get('Date')
                row['response_content_type'] = response.headers.get_content_type()
                if response.headers.get('Content-Length') and int(response.headers['Content-Length']) > ceiling:
                    row['error'] = 'advertised-size-cap'
                    return None
                while True:
                    if monotonic() - self.last > self.limits['per_response_deadline_seconds']:
                        raise TimeoutError
                    part = response.read(min(8192, ceiling - len(body)))
                    if not part:
                        if len(body) == ceiling:
                            row['error'] = 'body-size-cap'
                            return None
                        break
                    body.extend(part)
                if response.status == 204:
                    row['error'] = 'no-data'
                    return None
                row['body_sha256'] = sha(body)
                return json.loads(body, parse_float=Decimal)
        except HTTPError as e:
            row['http_status'] = e.code
            row['error'] = 'http-status'
            e.close()
        except URLError as e:
            row['error'] = 'network-' + type(e.reason).__name__
        except (TimeoutError, socket.timeout) as e:
            row['error'] = type(e).__name__
        except (ValueError, TypeError):
            row['error'] = 'invalid-response'
        finally:
            n = len(body)
            self.bytes += n
            row['body_bytes'] = n
            self.receipts.append(row)
        return None


def decimal(value):
    try:
        number = Decimal(value)
        return str(number) if number.is_finite() else None
    except (InvalidOperation, TypeError, ValueError):
        return None


def timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return int(parsed.timestamp() * 1000) if parsed.tzinfo else None
    except (OverflowError, ValueError):
        return None


def string(value):
    return value if isinstance(value, str) and ID.fullmatch(value) else None


def event_projection(plan, data):
    if not isinstance(data, dict) or data.get('type') != 'Feature':
        return None
    props = data.get('properties') or {}
    event_id = string(data.get('id'))
    if event_id is None:
        return None
    coordinate = ((data.get('geometry') or {}).get('coordinates') or [])[:3]
    products = props.get('products') or {}
    keep = []
    version_keys = set()
    the_type = plan['product_type']
    for product in products.get(the_type, []):
        if product.get('source') != plan['selected_source']:
            continue
        key = string(product.get('code'))
        update = product.get('updateTime')
        status = string(product.get('status'))
        expected_id = f"urn:usgs-product:{plan['selected_source']}:{the_type}:{key}:{update}"
        if key is None or not isinstance(update, int) or status is None or product.get('id') != expected_id:
            continue
        source = product.get('properties') or {}
        projected = {field: (timestamp(source.get(field)) if field == 'eventtime' else
                     string(source.get(field)) if field in ('eventsource', 'eventsourcecode', 'magnitude-type', 'review-status')
                     else decimal(source.get(field)))
                     for field in PROPERTIES}
        content = product.get('contents') or {}
        lastmod = Counter(str(isinstance(value.get('lastModified'), int)) for value in content.values()
                          if isinstance(value, dict))
        keep.append({'code': key, 'update_ms': update, 'status': status.upper(), 'origin': projected,
                     'origin_property_keys': sorted(source.keys()), 'product_metadata_keys': sorted(product.keys()),
                     'attachment_manifest_with_modified_time': lastmod['True']})
        if (key, update) in version_keys:
            raise ValueError('nonunique exact origin ID')
        version_keys.add((key, update))
    aliases = {value for source in (str(props.get('ids', '')).split(','), [event_id])
               for item in source if (value := string(item))}
    return {'id': event_id, 'aliases': sorted(aliases), 'latest_origin_ms': props.get('time'),
            'event_updated_ms': props.get('updated'), 'latest_coordinates': list(map(decimal, coordinate)),
            'origins': sorted(keep, key=lambda row: (row['code'], row['update_ms']))}


def event(reader, p, event_id, slot, superseded):
    assert string(event_id) is not None
    options = {'format': 'geojson', 'eventid': event_id}
    if superseded:
        options['includesuperseded'] = 'true'
    raw = reader.get(options, p['requests']['maximum_event_details_bytes'], slot)
    return event_projection(p, raw)


def run(p, work):
    reader = Reader(p)
    sentinel_id = p['sentinel_id']
    default = event(reader, p, sentinel_id, 'sentinel-default', False)
    history = event(reader, p, sentinel_id, 'sentinel-superseded', True)
    def identities(receipt):
        return {(row['code'], row['update_ms']) for row in receipt['origins']} if receipt else set()
    current, versions = identities(default), identities(history)
    superseded = versions - current
    current_codes = {key for key, _ in current}
    direct = sum(any(current_code == key and ended > began for current_code, ended in current)
                 for key, began in superseded)
    assert not (current - versions) or not direct
    sentinel = {
        'exact_current_origin_versions': len(current), 'exact_all_origin_versions': len(versions),
        'same_key_superseded_version_added': direct, 'same_response_identity': bool(default and history and default['id'] == history['id']),
        'current_product_keys_in_superseded_response': sorted(measured & current_codes) if (measured := {key for key, _ in versions}) else [],
        'first_public_visibility_clock_verified': False,
        'documented_event_and_creation_clocks_only': True,
    }
    if not direct or not sentinel['same_response_identity']:
        code = 'unreachable' if not default and not history else 'sentinel-historical-version-gate-unverified'
        write(work / 'source-private.json', {'sentinel': sentinel, 'disposition': code, 'blocks': [],
                                              'receipts': reader.receipts, 'network_body_bytes': reader.bytes})
        print('Superseded-origin sentinel unavailable; discovery remained unopened.')
        return
    blocks = []
    for block in p['blocks']:
        lat_a, lat_b = block['latitudes']
        lon_a, lon_b = block['longitudes']
        out = reader.get({**p['discovery'], 'starttime': block['start'], 'endtime': block['end'],
                          'minlatitude': lat_a, 'maxlatitude': lat_b, 'minlongitude': lon_a, 'maxlongitude': lon_b,
                          'minmagnitude': block['minimum_magnitude']}, p['requests']['maximum_discovery_bytes'],
                         block['name'] + '-discovery')
        excepted = out is None
        rows = [] if excepted else out.get('features', [])
        ids = [raw['id'] for raw in rows]
        assert len(ids) == len(set(ids)) and len(ids) <= p['discovery']['limit']
        values = []
        for ordinal, event_id in enumerate(ids):
            row = event(reader, p, event_id, f"{block['name']}-event-{ordinal + 1}", True)
            values.append(row)
        blocks.append({'name': block['name'], 'discovery_request_failed': excepted,
                       'discovered_count': len(ids), 'events': [row for row in values if row is not None]})
    write(work / 'source-private.json', {'sentinel': sentinel, 'disposition': 'creation-order-only', 'blocks': blocks,
                                         'receipts': reader.receipts, 'network_body_bytes': reader.bytes})
    print(f'Bounded pilot made {reader.count} metadata requests and retained typed origin projections.')


if __name__ == '__main__':
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    args = cli.parse_args()
    raw = (HERE / 'protocol.json').read_bytes()
    assert sha(raw) == PIN
    args.work.mkdir(mode=0o700)
    run(json.loads(raw), args.work)
