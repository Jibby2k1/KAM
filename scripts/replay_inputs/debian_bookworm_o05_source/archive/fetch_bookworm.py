"""Fetch only the two prospectively pinned Debian Bookworm compressed indexes."""
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parent
PLAN_PIN = 'e1c48d153f6be1b340996e803d501ccd960826bde75dacc6b3a844cb35366dc7'
AUTHORITY = ROOT.parent / 'kam-debian-bookworm-release/aggregate-receipt.json'


def load_checked(path, pin):
    value = path.read_bytes()
    assert sha256(value).hexdigest() == pin, path.name
    return json.loads(value)


def write_json(path, value):
    temp = path.with_suffix('.next')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def response_fields(path):
    fields = {}
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('HTTP/'):
            fields = {}
        elif ':' in line:
            name, value = line.split(':', 1)
            fields[name.lower()] = value.strip()
    return fields


def authority(plan):
    ref = load_checked(AUTHORITY, plan['authority_receipt_sha256'])
    left, right = ref['authenticated_bookworm_release_pins']
    assert ref['signed_metadata_identity_passed']
    assert [row['effective_import'] for row in (left, right)] == plan['fixed_effective_archive_endpoints']
    for release in (left, right):
        assert release['inrelease_sha256'] == plan['authority_control_inrelease_sha256']
        assert release['indexes'] == plan['index_content_pins']
    return ref


class Transfer:
    def __init__(self, plan):
        self.policy = plan['transfer_policy']
        self.directory = ROOT / 'transport'
        self.directory.mkdir(exist_ok=True)
        self.ledger = ROOT / 'transfer-ledger.json'
        self.pins = plan['index_content_pins']
        self.records = []
        self.verified = {}
        self.host = self.policy['host']
        self.cap = self.policy['hard_http_response_header_and_body_cap_bytes']
        self.header_cap = self.policy['per_response_header_cap_bytes']
        self.response_total = 0
        self.remaining_body = self.policy['signed_body_bytes']
        self.limit = self.policy['requests_maximum']
        assert self.remaining_body + self.limit * self.header_cap <= self.cap
        assert len(self.pins) == 2 and sorted(self.pins) == self.policy['only_paths']
        assert sum(entry['bytes'] for entry in self.pins.values()) == self.remaining_body
        self.cached_discovery = None
        if self.ledger.exists():
            # The preliminary HEAD returned the official SHA256-named route.
            # Continue that exact request instead of repeating it.
            earlier = json.loads(self.ledger.read_bytes())
            assert earlier['plan_sha256'] == PLAN_PIN and not earlier['verified_index_objects']
            record, = earlier['actual_requests']
            assert (record['method'], record['body_bytes'], record['status'], record['curl_exit']) == ('HEAD', 0, 302, 0)
            assert earlier['http_response_header_and_body_bytes'] == record['header_bytes'] <= self.header_cap
            self.records = [record]
            self.response_total = record['header_bytes']
            self.cached_discovery = response_fields(self.directory / '0.headers')
        self.save()

    def save(self):
        write_json(self.ledger, {
            'plan_sha256': PLAN_PIN,
            'hard_http_response_header_and_body_cap_bytes': self.cap,
            'http_response_header_and_body_bytes': self.response_total,
            'actual_requests': self.records,
            'verified_index_objects': self.verified,
        })

    def request(self, url, role, permitted):
        assert len(self.records) < self.limit
        assert self.response_total + self.remaining_body + (self.limit - len(self.records)) * self.header_cap <= self.cap
        base = self.directory / str(len(self.records))
        headers, body = base.with_suffix('.headers'), base.with_suffix('.body')
        command = [
            'curl', '--silent', '--show-error', '--connect-timeout', '8', '--max-time', '50',
            '--proto', '=https', '--dump-header', str(headers), '--output', str(body),
            '--write-out', '%{http_code} %{size_header} %{size_download} %{url_effective}',
        ]
        command += ['--head'] if role == 'discover' else ['--max-filesize', str(permitted)]
        result = subprocess.run([*command, url], text=True, capture_output=True)
        matched = re.fullmatch(r'(\d{3}) (\d+) (\d+) (https://\S+)', result.stdout)
        assert matched and matched[4] == url, 'Publisher endpoint verification failed'
        status, header_bytes, body_bytes = map(int, matched.groups()[:3])
        self.response_total += header_bytes + body_bytes
        self.records.append(dict(method='HEAD' if role == 'discover' else 'GET', header_bytes=header_bytes,
                                 body_bytes=body_bytes, status=status, curl_exit=result.returncode))
        self.save()
        assert self.response_total <= self.cap and header_bytes <= self.header_cap
        assert result.returncode == 0, 'Bounded index request failed'
        if role == 'discover':
            assert body_bytes == 0 and status in {200, 301, 302, 303, 307, 308}
        else:
            assert status == 200 and body_bytes == body.stat().st_size == permitted
            self.remaining_body -= body_bytes
        return status, response_fields(headers), body

    def acquire(self, path, pin):
        capture, code = (self.policy[key] for key in ('prefix_capture', 'codename'))
        locator = f'https://{self.host}/archive/debian/{capture}/dists/{code}/{path}'
        if self.cached_discovery is not None:
            assert path == sorted(self.pins)[0]
            status, fields = 302, self.cached_discovery
            self.cached_discovery = None
        else:
            status, fields, _ = self.request(locator, 'discover', 0)
        transport_sha1 = None
        if status != 200:
            locator = urljoin(locator, fields['location'])
            parsed = urlsplit(locator)
            assert (parsed.scheme, parsed.netloc, parsed.query, parsed.fragment) == ('https', self.host, '', '')
            names = '|'.join(re.escape(name) for name in (path.rsplit('/', 1)[-1], pin['sha256']))
            pattern = r'/file/([0-9a-f]{40})(?:/(?:' + names + r'))?'
            named = re.fullmatch(pattern, parsed.path)
            assert named, 'Redirect outside the two signed object routes'
            transport_sha1 = named[1]
        _, _, body = self.request(locator, 'index_body', pin['bytes'])
        contents = body.read_bytes()
        assert sha256(contents).hexdigest() == pin['sha256'], 'Signed SHA256 mismatch'
        if transport_sha1:
            assert sha1(contents).hexdigest() == transport_sha1
        body.replace(self.directory / (pin['sha256'] + '.xz'))
        self.verified[path] = pin
        self.save()


def main():
    plan = load_checked(ROOT / 'plan.json', PLAN_PIN)
    authority(plan)
    transfer = Transfer(plan)
    for path, pin in sorted(transfer.pins.items()):
        transfer.acquire(path, pin)
    assert transfer.remaining_body == 0 and transfer.verified == transfer.pins
    print(f'All signed index objects verified. Response bytes: {transfer.response_total:,}.')


if __name__ == '__main__':
    os.umask(0o077)
    main()
