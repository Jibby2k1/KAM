"""Retrieve the exact sixteen prospective signed index objects under a fixed byte ledger."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Lock
from urllib.parse import urljoin, urlsplit

from lock import MAIN, ROOT, pinned

PLAN_PIN = 'da8b84e80b1312259c02c5838850d48bc3bf8c0d82d6ac60e9201d79c1d1e9ff'


def compressed_file(digest, record):
    parent = {
        'authorized_new': ROOT/'transport',
        'registered_cache': MAIN/'indexes',
        'bookworm_o05_cache': ROOT.parent/'kam-debian-bookworm-o05-source/transport',
    }[record['location']]
    return parent / (digest+'.xz')


def file_digest(path, algorithm=sha256):
    with path.open('rb') as file:
        token = algorithm()
        for piece in iter(lambda: file.read(1024*1024),b''):
            token.update(piece)
    return token.hexdigest()


def write_json(path, value):
    temp=path.with_suffix('.next')
    temp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    temp.replace(path)


def response_fields(path):
    fields={}
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('HTTP/'):
            fields={}
        elif ':' in line:
            name,value=line.split(':',1)
            fields[name.lower()]=value.strip()
    return fields


class Transport:
    def __init__(self, plan):
        self.policy=plan['bounded_acquisition']
        self.host=self.policy['official_host']
        self.ledger=ROOT/'transfer-ledger.json'
        assert not self.ledger.exists(), 'The prospectively locked acquisition already started'
        self.cache=ROOT/'transport'
        self.cache.mkdir()
        self.objects={key:r for key,r in plan['source_index_objects_by_sha256'].items()
                      if r['location']=='authorized_new'}
        self.cap=self.policy['hard_actual_http_response_header_body_cap_bytes']
        self.hcap=self.policy['max_response_header_bytes']
        self.response={key:[] for key in self.objects}
        self.verified={}
        self.lock=Lock()
        assert len(self.objects)==self.policy['authorized_new_objects']==16
        self.sizes=sum(record['bytes'] for record in self.objects.values())
        assert self.sizes==self.policy['authorized_signed_compressed_bytes']==174_979_840
        assert self.sizes+self.hcap*2*len(self.objects)<=self.cap
        self.save()

    def save(self):
        total=sum(row['body_bytes']+row['header_bytes'] for calls in self.response.values() for row in calls)
        write_json(self.ledger,dict(plan_sha256=PLAN_PIN,hard_actual_header_and_body_cap_bytes=self.cap,
                                    actual_response_header_and_body_bytes=total,signed_compressed_payload_bytes=self.sizes,
                                    actual_request_ledger=self.response, verified_new_index_objects=self.verified))
        assert total<=self.cap
        return total

    def request(self,digest,url,head,object_size):
        base=self.cache/(digest+('.head' if head else '.get'))
        headers=base.with_suffix(base.suffix+'.headers')
        body=base.with_suffix(base.suffix+'.body')
        cmd=['curl','--silent','--show-error','--connect-timeout','10','--max-time','75','--proto','=https',
             '--dump-header',str(headers),'--output',str(body),
             '--write-out','%{http_code} %{size_header} %{size_download} %{url_effective}']
        cmd += ['--head'] if head else ['--max-filesize',str(object_size)]
        result=subprocess.run([*cmd,url],capture_output=True,text=True)
        match=re.fullmatch(r'(\d{3}) (\d+) (\d+) (https://\S+)',result.stdout)
        assert match and match[4]==url, 'Unexpected publisher request scope'
        status,h,n=map(int,match.groups()[:3])
        with self.lock:
            calls=self.response[digest]
            assert len(calls)<self.policy['max_requests_per_object']
            calls.append(dict(method='HEAD' if head else 'GET',status=status,header_bytes=h,body_bytes=n,
                              exit_code=result.returncode))
            self.save()
        assert result.returncode==0 and h<=self.hcap, (digest,'Bounded publisher request failed')
        if head:
            assert not n and status in {200,301,302,303,307,308}, (digest,status)
        else:
            assert status==200 and n==object_size and body.stat().st_size==n, (digest,status,n)
        return status,response_fields(headers),body

    def acquire(self,job):
        digest,record=job
        route=record['exact_archive_path']
        assert re.fullmatch(r'/archive/debian/[0-9]{8}T[0-9]{6}Z/dists/(?:sid|trixie)/main/(?:binary-amd64/Packages|source/Sources)\.xz',route)
        url=f'https://{self.host}{route}'
        status,head,_=self.request(digest,url,True,record['bytes'])
        transport_digest=None
        if status!=200:
            url=urljoin(url,head['location'])
            result=urlsplit(url)
            assert (result.scheme,result.netloc,result.query,result.fragment)==('https',self.host,'','')
            allowed='|'.join(re.escape(s) for s in (record['index_path'].rsplit('/',1)[-1],digest))
            key=re.fullmatch(r'/file/([0-9a-f]{40})(?:/(?:'+allowed+r'))?',result.path)
            assert key, (digest,'Publisher redirect outside the manifest object')
            transport_digest=key[1]
        _,_,body=self.request(digest,url,False,record['bytes'])
        assert file_digest(body)==digest
        if transport_digest:
            assert file_digest(body,sha1)==transport_digest
        body.replace(compressed_file(digest,record))
        with self.lock:
            self.verified[digest]={'bytes':record['bytes'],'exact_signed_checksum':True}
            self.save()
        return digest


def main():
    plan=pinned(ROOT/'plan.json',PLAN_PIN)
    transfer=Transport(plan)
    failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(transfer.acquire,entry) for entry in transfer.objects.items()]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                failures.append(repr(error))
    total=transfer.save()
    print(f'Verified {len(transfer.verified)} of 16 signed index objects, {total:,} HTTP response bytes.')
    if failures:
        raise RuntimeError(f'Locked acquisition incomplete: {failures}')
    assert set(transfer.verified)==set(transfer.objects)


if __name__=='__main__':
    os.umask(0o077)
    main()
