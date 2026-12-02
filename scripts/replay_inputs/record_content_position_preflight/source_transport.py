"""Bounded ReCoRD v2 transfer and ZIP directory attestation only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler
from zipfile import ZipFile


HERE=Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('Publisher redirected the fixed transport')


def file_digest(path):
    state=sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024),b''):
            state.update(block)
    return state.hexdigest()


def header_matches(headers, spec):
    require(headers.get('Content-Type','').split(';')[0]=='application/zip'
            and headers.get('Content-Encoding','identity')=='identity'
            and headers.get('Content-Length')==str(spec['bytes'])
            and headers.get('ETag','').strip('"')==spec['etag']
            and headers.get('x-amz-version-id')==spec['s3_version'],
            'Official size, MIME or object revision header disagreed')


def intake(archive, spec, remote=False):
    require(archive.stat().st_size==spec['bytes'] and file_digest(archive)==spec['sha256'],
            'Official full archive size or SHA-256 disagreed')
    with ZipFile(archive) as z:
        files=[entry for entry in z.infolist() if not entry.is_dir()]
        members={e.filename:e for e in files}
        expected={spec['allowed_native_member'],*spec['physically_unopened_members']}
        require(len(files)==len(members) and set(members)==expected,'Unexpected, missing or duplicate ZIP member')
        train=members[spec['allowed_native_member']]
        require(0<train.file_size<=spec['maximum_training_uncompressed_bytes'] and not (train.flag_bits & 1),
                'Wrong native training member extent or unsupported encryption')
        meta={'train_member_crc32':format(train.CRC,'08x'),'train_member_uncompressed_bytes':train.file_size,
              'train_member_compressed_bytes':train.compress_size}
    return {'status':'full-archive-and-zip-directory-authenticated','archive_sha256':spec['sha256'],
            'archive_bytes':spec['bytes'],'member':spec['allowed_native_member'],**meta,
            'official_dev_and_test_bodies_opened':False,'training_body_opened':False,
            'direct_transport_this_run':remote}


def fetch(archive, spec):
    require(not archive.exists(),'Publisher archive output must be fresh')
    pending=archive.with_suffix('.pending')
    op=build_opener(NoRedirect)
    req=Request(spec['url'],headers={'Accept-Encoding':'identity','If-Match':f'"{spec["etag"]}"'})
    with op.open(req,timeout=20) as response:
        require(response.status==200 and response.url==spec['url'],'Noncanonical official response')
        header_matches(response.headers,spec)
        state=sha256()
        count=0
        with pending.open('xb') as f:
            pending.chmod(0o600)
            while count<spec['bytes']:
                block=response.read(min(1024*1024,spec['bytes']-count))
                if not block:
                    break
                count+=len(block)
                require(count<=spec['max_actual_bytes'],'Transfer exceeds maximum bytes')
                state.update(block)
                f.write(block)
        require(count==spec['bytes'] and not response.read(1) and state.hexdigest()==spec['sha256'],
                'Fixed official archive transfer was incomplete or mismatched')
        receipt=intake(pending,spec,True)
        pending.rename(archive)
    return receipt


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--receipt',required=True,type=Path)
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    require(not a.receipt.exists(),'Transport receipt output must be fresh')
    spec=json.loads((HERE/'SOURCE_LOCK.json').read_bytes())['archive']
    receipt=fetch(a.archive,spec) if a.fetch else intake(a.archive,spec)
    with a.receipt.open('x') as f:
        json.dump(receipt,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
