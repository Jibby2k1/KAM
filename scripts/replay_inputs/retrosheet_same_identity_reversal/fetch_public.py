"""Acquire only the five publisher-listed ZIP files, with strict aggregate limits."""
from pathlib import Path
import hashlib,json,re,urllib.request

P=Path('.')
BASE='https://www.retrosheet.org'
SEASONS=(1974,1977,1980,1983)
ROOT={f'gl{year}.zip':f'{BASE}/gamelogs/gl{year}.zip' for year in SEASONS}|{'teams.zip':f'{BASE}/teams.zip'}
DOCS={'index.html':('https://www.retrosheet.org/gamelogs/index.html','a7064d7b44df20ac5d011905747b2233e24da2654211230e7ff873780f9037f5'),
      'glfields.txt':('https://www.retrosheet.org/gamelogs/glfields.txt','399aea2c74af36da766bb38c97455c641730eb37d53c9d4948c5929931f9cc98')}
CREDIT='The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".'
BUDGET=5_000_000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('Publisher source redirect violates exact path pin')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_docs():
    sources={}
    for name,(url,pin) in DOCS.items():
        raw=(P/name).read_bytes()
        assert sha(raw)==pin
        sources[name]={'url':url,'sha256':pin,'bytes':len(raw)}
    html=(P/'index.html').read_text()
    if CREDIT not in re.sub(r'\s+',' ',html) or not all(f'href="{url}"' in html for url in ROOT.values()):
        raise ValueError('Publisher index lacks original credit or exact source paths')
    return sources


def main():
    sources=load_docs()
    client=urllib.request.build_opener(NoRedirect())
    def open_url(url,method):
        req=urllib.request.Request(url,headers={'User-Agent':'KAM public source qualification (bounded source audit)'},method=method)
        return client.open(req,timeout=10)
    manifest={}
    for name,url in ROOT.items():
        with open_url(url,'HEAD') as req:
            h=req.headers
            if req.status!=200 or req.url!=url or h.get_content_type() not in ('application/zip','application/octet-stream'):
                raise ValueError('Publisher returned unexpected ZIP source')
            manifest[name]={'url':url,'bytes':int(h['Content-Length']),'etag':h['ETag'],'last_modified':h['Last-Modified']}
    if any(not 0<item['bytes']<BUDGET or not item['etag'] or not item['last_modified'] for item in manifest.values()):
        raise ValueError('Missing bounded exact publisher HEAD identity')
    if sum(v['bytes'] for v in manifest.values())+sum(v['bytes'] for v in sources.values())>BUDGET:
        raise ValueError('Selected publisher archive metadata exceeds total transfer cap')
    for name,spec in manifest.items():
        with open_url(spec['url'],'GET') as req:
            if req.status!=200 or req.url!=spec['url'] or (int(req.headers['Content-Length']),req.headers['ETag'],req.headers['Last-Modified'])!=(spec['bytes'],spec['etag'],spec['last_modified']):
                raise ValueError('Source changed since metadata preflight')
            raw=req.read(spec['bytes']+1)
        if len(raw)!=spec['bytes'] or not raw.startswith(b'PK\x03\x04'):
            raise ValueError('Verified ZIP length or magic mismatch')
        spec['sha256']=sha(raw)
        with (P/name).open('xb') as f:
            f.write(raw)
    out={'seasons':list(SEASONS),'archive_and_document_payload_bytes':sum(v['bytes'] for v in manifest.values())+sum(v['bytes'] for v in sources.values()),
         'not_used_to_score_model':True,'archive_contents_not_opened_by_acquisition':True,'archives':manifest,'documents':sources,'credit':CREDIT}
    with (P/'source-receipt.json').open('x') as f:
        f.write(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(sha((P/'source-receipt.json').read_bytes()),out['archive_and_document_payload_bytes'])


if __name__=='__main__':
    main()
