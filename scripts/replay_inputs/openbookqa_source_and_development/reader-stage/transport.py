"""Bound one author OpenBookQA transport and authenticate its ZIP directory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler
from zipfile import ZipFile


HERE=Path(__file__).resolve().parent


def require(check, message):
    if not check:
        raise ValueError(message)


def file_digest(path):
    x=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            x.update(b)
    return x.hexdigest()


def verified(path, pin):
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==pin,'Wrong exact committed artifact')
    return json.loads(raw)


def record(path,obj):
    raw=(json.dumps(obj,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
    with path.open('xb') as f: f.write(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('Official dataset URL redirected')


def members(spec):
    return {spec['member_base']+leaf for leaf in (*spec['main'].values(),*spec['additional'].values(),spec['openbook'])}


def inspect_zip(path,spec):
    require(path.stat().st_size==spec['bytes'] and file_digest(path)==spec['sha256'],'Official archive byte identity mismatch')
    with ZipFile(path) as z:
        files=[i for i in z.infolist() if not i.is_dir()]
        known={i.filename:i for i in files}
        require(len(known)==len(files) and members(spec)<=known.keys(),'Unexpected source directory or duplicate ZIP member')
        needed={name:{'length':known[name].file_size,'crc32':format(known[name].CRC,'08x')} for name in sorted(members(spec))}
        require(all(0<x['length']<=2_000_000 for x in needed.values()),'Unbounded intended member extent')
    return {'archive_sha256':spec['sha256'],'archive_bytes':spec['bytes'],'declared_only_members':needed,
            'native_members_decoded':False,'archive_identity_passed':True}


def get(path,spec):
    require(not path.exists(),'Source transport output must be fresh')
    pending=path.with_suffix('.pending')
    req=Request(spec['url'],headers={'Accept-Encoding':'identity','If-Match':f'"{spec["etag"]}"'})
    o=build_opener(NoRedirect)
    with o.open(req,timeout=20) as f:
        h=f.headers
        require(f.status==200 and f.url==spec['url'] and h.get('Content-Type','').split(';')[0]=='application/zip'
                and h.get('Content-Encoding','identity')=='identity' and h.get('Content-Length')==str(spec['bytes'])
                and h.get('ETag','').strip('"')==spec['etag'] and h.get('x-amz-version-id')==spec['version'],
                'Official header or version differs')
        with pending.open('xb') as disk:
            pending.chmod(0o600)
            bytes_so_far=0
            while True:
                b=f.read(64*1024)
                if not b: break
                bytes_so_far+=len(b)
                require(bytes_so_far<=spec['maximum_actual_bytes'],'Declared maximum source budget exceeded')
                disk.write(b)
    evidence=inspect_zip(pending,spec)
    pending.rename(path)
    return evidence


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('archive','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--lock-sha256',required=True)
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    lock=verified(HERE/'E252_LOCK.json',a.lock_sha256)
    z=get(a.archive,lock['archive']) if a.fetch else inspect_zip(a.archive,lock['archive'])
    print(record(a.out,{'study':lock['study'],'source_lock_sha256':a.lock_sha256,'fetch_this_run':a.fetch,**z}))
