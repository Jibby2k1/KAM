"""Optional separately authorized one-object capture of the repaired HiTab annotation."""
from argparse import ArgumentParser
from contextlib import closing
import http.client
from pathlib import Path
import signal
import ssl

import annotation_upper_e475 as c

HOST = 'raw.githubusercontent.com'
URL_PATH = f'/microsoft/HiTab/{c.REVISION}/{c.RAW_PATH}'
RELEVANT = {'content-length', 'content-type', 'etag', 'content-encoding', 'location', 'transfer-encoding'}


def capture(connect, size=c.OBJECT_BYTES, blob=c.BLOB):
    with closing(connect(HOST)) as conn:
        conn.request('GET', URL_PATH, headers={'Accept': 'text/plain', 'Accept-Encoding': 'identity', 'Connection': 'close'})
        response = conn.getresponse()
        c.need(response.status == 200, 'single-200-repaired-annotation-response')
        fields = {}
        for key, value in response.getheaders():
            key = key.lower()
            if key in RELEVANT:
                c.need(key not in fields, 'duplicate-transport-binding-header')
                fields[key] = value
        c.need(fields.get('content-length') == str(size) and fields.get('content-type') == c.RAW_MEDIA
               and fields.get('etag') == f'"{c.RAW_ETAG}"' and fields.get('content-encoding', 'identity') == 'identity'
               and 'location' not in fields and 'transfer-encoding' not in fields, 'repaired-annotation-transport-bindings')
        raw = response.read(size+1)
        c.check_body(raw, size, blob)
    return raw


def alarm(*_):
    raise c.Stop('repaired-annotation-transport-deadline')


def download(args):
    c.locked_stage(args.stage_sha256)
    out = args.output
    c.need(out.is_absolute() and out.parent == out.parent.resolve() and not out.exists() and not out.is_symlink(),
           'fresh-owner-output-directory')
    previous = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(35)
    try:
        raw = capture(lambda host: http.client.HTTPSConnection(host, timeout=15, context=ssl.create_default_context()))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    out.mkdir(mode=0o700)
    c.owner_write(out/'annotation.private.jsonl', raw)
    report = c.encode({'study': c.STUDY, 'role': 'publisher-qualitycheck-test', 'repo_revision': c.REVISION,
                       'source_git_blob_sha1': c.BLOB, 'source_sha256': c.digest(raw), 'source_bytes': len(raw),
                       'stage_sha256': args.stage_sha256, 'protocol_sha256': c.PROTOCOL, 'object_requests': 1,
                       'redirects': 0, 'table_archive_opened': False})
    c.owner_write(out/'transport.safe.json', report)
    return c.digest(report)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--stage-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    try:
        print(download(p.parse_args()))
    except c.Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, ValueError, TypeError, http.client.HTTPException):
        raise SystemExit('E475 one-object transfer stopped before receipt.') from None


if __name__ == '__main__':
    main()
