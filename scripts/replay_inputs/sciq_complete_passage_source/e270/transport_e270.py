"""Bounded original Ai2 SciQ archive acquisition or exact local reuse."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
import signal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
LOCK_SHA = '44655b1b005260c08e117309f63e2dd825c8352fa403994e72412f675df08463'
STUDY = 'kam-e270-sciq-original-publisher-source-v1'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(raw):
    return sha256(raw).hexdigest()


def pack(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()


def checked(path, digest, cap):
    size=path.stat().st_size
    need(0<size<=cap,'pinned file outside declared physical bytes')
    raw=path.read_bytes()
    need(len(raw)==size and pin(raw)==digest,'physical bytes do not match the requested pinned object')
    return raw


def lock():
    return json.loads(checked(HERE/'SOURCE_LOCK_E270.json',LOCK_SHA,65536))


def write(path, raw):
    with open(path,'xb',opener=lambda item,flags: os.open(item,flags,0o600)) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return pin(raw)


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def channel(stream, size):
    read = bytearray()
    while len(read) <= size:
        chunk = stream.read(min(size + 1 - len(read),65536))
        if not chunk:
            break
        read.extend(chunk)
    need(len(read)==size,'publisher object has a different decoded size')
    return bytes(read)


def fetch(spec):
    req = Request(spec['url'],headers={'Accept-Encoding':'identity','Accept':'application/zip',
                                     'User-Agent':'KAM-SciQ-NC-Research/1.0 (+https://github.com/Jibby2k1/KAM)'})
    client = build_opener(ProxyHandler({}),RejectRedirect())
    with client.open(req, timeout=spec['network_request_timeout_s']) as got:
        headers = got.headers
        need(got.status==200 and got.geturl()==spec['url'] and headers.get_content_type()=='application/zip' and
             headers.get('Content-Encoding','identity')=='identity' and headers.get('ETag')=='"'+spec['etag']+'"' and
             headers.get('Last-Modified')==spec['last_modified'] and headers.get('x-amz-version-id')==spec['s3_version'],
             'official GET headers differ from admitted representation')
        declared = headers.get('Content-Length')
        need(declared is None or declared==str(spec['bytes']),'declared representation length differs')
        raw = channel(got,spec['bytes'])
        need(pin(raw)==spec['sha256'],'exact publisher archive digest differs')
    return raw


def bounded_fetch(spec):
    def deadline(_signum,_frame):
        raise TimeoutError('fixed original-object wall clock exceeded')
    previous = signal.signal(signal.SIGALRM,deadline)
    signal.setitimer(signal.ITIMER_REAL,spec['network_request_timeout_s'])
    try:
        return fetch(spec)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def inspect(path, cfg):
    spec = cfg['archive']
    need(path.stat().st_size==spec['bytes'],'original physical archive byte difference')
    checked(path,spec['sha256'],spec['bytes'])
    entries={}
    with ZipFile(path) as z:
        names=z.namelist()
        for role,item in cfg['roles'].items():
            name=item['member']
            need(names.count(name)==1,'single registered role member required in ZIP directory')
            info=z.getinfo(name)
            need(not info.is_dir() and not info.flag_bits & 1 and 0<info.file_size<=item['decoded_cap'] and
                 0<info.compress_size<=spec['bytes'] and (info.external_attr>>16)&0o170000 != 0o120000,
                 'registered stored member exceeds envelope or is encrypted/link')
            entries[role]={'member':name,'declared_decoded_bytes':info.file_size,'compressed_bytes':info.compress_size,
                           'zip_crc32':f'{info.CRC:08x}','expected_rows':item['rows']}
    need(sum(v['declared_decoded_bytes'] for v in entries.values())<=spec['decoded_all_registered_member_cap'],
         'combined member envelope exceeded')
    return entries


def verify_receipt(archive, receipt_path, receipt_sha, cfg):
    prior = json.loads(checked(receipt_path,receipt_sha,65536))
    expected = inspect(archive,cfg)
    need(prior['status']=='original_opaque_archive_verified' and prior['study']==cfg['study'] and
         prior['source_lock_sha256']==LOCK_SHA and prior['archive_sha256']==cfg['archive']['sha256'] and
         prior['archive_bytes']==cfg['archive']['bytes'] and prior['registered_members']==expected and
         prior['members_decompressed']==0 and prior['native_labels_decoded']==0,'transport receipt not bound to admitted archive')
    return prior


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    args=p.parse_args()
    cfg=lock()
    need(args.output.parent.stat().st_mode & 0o077 == 0 and not args.output.exists(), 'fresh owner-only transport receipt required')
    if args.fetch:
        need(args.archive.parent.stat().st_mode & 0o077==0 and not args.archive.exists(),'fresh owner-only archive destination required')
        with TemporaryDirectory(dir=args.archive.parent,prefix='.sciq-e270-') as t:
            pending=Path(t)/'pending.zip'
            write(pending,bounded_fetch(cfg['archive']))
            verified=inspect(pending,cfg)
            need(not args.archive.exists(),'archive destination changed')
            pending.rename(args.archive)
    else:
        verified=inspect(args.archive,cfg)
    record={'study':cfg['study'],'status':'original_opaque_archive_verified','source_lock_sha256':LOCK_SHA,
            'archive_sha256':cfg['archive']['sha256'],'archive_bytes':cfg['archive']['bytes'],'network_gets':int(args.fetch),
            'registered_members':verified,'members_decompressed':0,'native_labels_decoded':0}
    print(pack({'status':record['status'],'receipt_sha256':write(args.output,pack(record))}).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        print(pack({'status':'E270-transport-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
