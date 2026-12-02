"""Exactly one bound owner-local transfer of the three author split objects."""
from argparse import ArgumentParser
from hashlib import md5, sha256
import json
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parent
PROSPECTIVE_PIN = '69ff29df5f373cea0a0257eb9a3d6880d3719ca094922ba1c7fe17a975057583'
TRANSPORT_PIN = '733b5db2ac33efb08f25d9dfb58bd94e7dcf27208541bc0b18fed66241b2659b'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def load_plan():
    require(pin(ROOT / 'PROSPECTIVE_E319.md') == PROSPECTIVE_PIN, 'changed source protocol')
    path = ROOT / 'TRANSPORT_E319.json'
    require(pin(path) == TRANSPORT_PIN, 'changed source transport plan')
    return json.loads(path.read_bytes())


class NoneRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def acquire(where):
    plan = load_plan()
    objects = plan['objects']
    origin = plan['origin']
    require(set(objects) == {'train_exclusion', 'development', 'paragraph_topic_partition'}, 'unsafe transport roles')
    require(sum(x['bytes'] for x in objects.values()) == plan['expected_total_body_bytes'] < plan['allowed_total_response_body_bytes'],
            'invalid absolute transfer ceiling')
    where.mkdir(mode=0o700, parents=False, exist_ok=False)
    results = {}
    bytes_read = 0
    client = build_opener(NoneRedirect)
    for role, obj in objects.items():
        assert not obj['test_question_data']
        exact_etag = f'"{obj["etag"]}"'
        req = Request(origin + obj['path'], headers={'If-Match': exact_etag, 'Accept-Encoding': 'identity',
                                                   'User-Agent': 'KAM published WIQA source verification'})
        with client.open(req, timeout=30) as response:
            require(response.status == 200 and response.url == origin + obj['path'] and
                    response.headers.get('Content-Length') == str(obj['bytes']) and
                    response.headers.get('ETag') == exact_etag and response.headers.get('Last-Modified') == obj['last_modified'] and
                    response.headers.get('Content-Encoding') in (None, 'identity'), 'official pinned transport metadata differs')
            artifact = where / f'{role}.private'
            strong = sha256()
            single_part = '-' not in obj['etag']
            integrity = md5(usedforsecurity=False) if single_part else None
            remaining = obj['bytes']
            with artifact.open('xb') as target:
                while remaining:
                    budget = plan['allowed_total_response_body_bytes'] - bytes_read
                    require(budget > 0, 'body-byte cap')
                    chunk = response.read(min(1024 * 1024, remaining, budget))
                    require(bool(chunk), 'short official object')
                    target.write(chunk)
                    strong.update(chunk)
                    if single_part:
                        integrity.update(chunk)
                    remaining -= len(chunk)
                    bytes_read += len(chunk)
            require(response.read(1) == b'', 'official object longer than promised')
        if single_part:
            require(integrity.hexdigest() == obj['etag'], 'simple publisher ETag content mismatch')
        require(artifact.stat().st_size == obj['bytes'] and pin(artifact) == strong.hexdigest(), 'owner-local stored bytes differ')
        results[role] = {'bytes': obj['bytes'], 'body_sha256': strong.hexdigest(), 'publisher_etag': obj['etag'],
                         'publisher_last_modified': obj['last_modified'], 'whole_file_md5_verified': single_part,
                         'archive_or_test_body_fetched': False}
    require(bytes_read == plan['expected_total_body_bytes'], 'actual publisher byte count differs')
    receipt = {'study': plan['study'], 'protocol_sha256': PROSPECTIVE_PIN, 'transport_plan_sha256': TRANSPORT_PIN,
               'fetched_body_bytes': bytes_read, 'official_test_question_bytes_read': 0, 'official_zip_fetched': False,
               'objects': results, 'native_row_interpretation_before_seal': False}
    output = where / 'transport-receipt.safe.json'
    with output.open('x') as handle:
        handle.write(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    print('E319 acquired and sealed; count-only transport SHA-256', pin(output))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('private_dir', type=Path)
    acquire(parser.parse_args().private_dir)
