"""Find only official O*NET 30.3 data links and bodyless HEAD metadata."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.parse import unquote,urljoin,urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler

HERE=Path(__file__).resolve().parent
ORIGIN='https://www.onetcenter.org'
USER_AGENT='KAM public occupational taxonomy research (https://github.com/Jibby2k1/KAM)'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.words=[]
        self.links=[]
        self.anchor=None
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            self.anchor=[dict(attrs).get('href'),'']
    def handle_data(self,data):
        self.words.append(data)
        if self.anchor is not None:
            self.anchor[1]+=data
    def handle_endtag(self,tag):
        if tag=='a' and self.anchor is not None:
            self.links.append(tuple(self.anchor))
            self.anchor=None
    def has(self,text):
        return text.casefold() in ' '.join(' '.join(self.words).split()).casefold()


def need(cond,reason):
    if not cond:
        raise ValueError(reason)


def canonical_json(doc):
    return (json.dumps(doc,indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n').encode()


def strict_path(url):
    p=urlsplit(url)
    need(p.scheme=='https' and p.netloc=='www.onetcenter.org' and not p.query and not p.fragment,
         'unregistered publisher origin or nonliteral route')
    return unquote(p.path)


def preflight(output):
    spec=json.loads((HERE/'metadata_plan.json').read_bytes())
    original=(HERE/'metadata-preflight.json').read_bytes()
    need(sha256(original).hexdigest()=='a2727c0d9c78d77272b6ed67a54428f34b90956a065a743f23d5fa9deda0939a' and json.loads(original)['dataset_head_attempts']==0,
         'the previous catalog documentation stop differs')
    limits=spec['metadata_transport']
    opener=build_opener(NoRedirect())
    last=-1000.
    receipt={'study':spec['study'],'scope':'official HTML schema plus text HEAD only','document_attempts':0,
             'dataset_head_attempts':0,'metadata_bytes':0,'data_bytes':0,'errors':[],
             'documents':{},'dataset_heads':{},'admitted_for_future_bounded_body_review':False,
             'original_archive_html_was_not_retried':True,'edition_license_independently_verified_in_publisher_documentation':True}
    pages={}

    def fetch(url,method):
        nonlocal last
        strict_path(url)
        wait=limits['minimum_serial_pacing_seconds']-(monotonic()-last)
        if wait>0:
            sleep(wait)
        last=monotonic()
        return opener.open(Request(url,method=method,headers={'User-Agent':USER_AGENT,'Accept-Encoding':'identity'}),timeout=15)

    request=''
    with output.open('xb') as out:
        try:
            for name in ('title_schema','occupation_schema'):
                url=spec['documents'][name]
                request=name
                receipt['document_attempts']+=1
                with fetch(url,'GET') as response:
                    need(response.geturl()==url and response.status==200 and response.headers.get_content_type()=='text/html',
                         'unpermitted redirect or wrong HTML metadata type')
                    bound=min(limits['response_metadata_cap'],limits['metadata_cap_total']-receipt['metadata_bytes'])
                    need(bound>0,'metadata byte ceiling reached')
                    raw=response.read(bound)
                    receipt['metadata_bytes']+=len(raw)
                    need(len(raw)<bound,'metadata body exceeded admitted byte ceiling')
                    page=Page()
                    page.feed(raw.decode(response.headers.get_content_charset() or 'utf-8'))
                    receipt['documents'][name]={'url':url,'sha256':sha256(raw).hexdigest(),'bytes':len(raw)}
                    pages[name]=page
            rules={'title_schema':('Job Titles.txt','57,543','Source(s)'),
                   'occupation_schema':('Occupation Data.txt','1,016','Description')}
            for name,(label,count,field) in rules.items():
                request=name+':HEAD'
                source=pages[name]
                need(source.has(count) and source.has(field),'official exact dictionary schema/row-count confirmation failed')
                options={urljoin(spec['documents'][name],href) for href,text in source.links if href and text.strip()==label}
                need(len(options)==1,'missing or disputed official download route')
                url,=options
                need(strict_path(url).startswith('/dl_files/database/db_30_3_text/') and strict_path(url).endswith('/'+label),
                     'published route is not a fixed dedicated release file')
                receipt['dataset_head_attempts']+=1
                with fetch(url,'HEAD') as response:
                    h={name:response.headers.get(name) for name in ('content-length','content-type','last-modified','etag','content-encoding')}
                    receipt['dataset_heads'][label]={'url':url,'status':response.status,'headers':h,'data_bytes_read':0}
                    need(response.geturl()==url and response.status==200 and h['content-encoding'] in (None,'identity')
                         and response.headers.get_content_type() in ('text/plain','text/tab-separated-values','application/octet-stream'),
                         'expected direct official text metadata with identity encoding')
                    strong=bool(h['etag'] and re.fullmatch(r'"[^"\r\n]+"',h['etag']))
                    if not strong:
                        need(h['last-modified'],'source has no publisher identity validator')
                        parsedate_to_datetime(h['last-modified'])
                    need(0<int(h['content-length'] or 0)<spec['future_body_limits']['combined_byte_cap'],'bodyless length out of cap')
                    receipt['dataset_heads'][label]['validator']='etag' if strong else 'last-modified'
            total=sum(int(z['headers']['content-length']) for z in receipt['dataset_heads'].values())
            need(total<spec['future_body_limits']['combined_byte_cap'],'combined text metadata exceeds future cap')
            receipt['future_pending_exact_text_bytes']=total
            receipt['admitted_for_future_bounded_body_review']=True
        except(HTTPError,URLError,OSError,ValueError) as e:
            receipt['errors'].append({'request':request,'reason':str(e)[:210],'type':type(e).__name__,'http_status':getattr(e,'code',None)})
        out.write(canonical_json(receipt))
    return receipt


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--output',required=True,type=Path)
    args=a.parse_args()
    print(canonical_json(preflight(args.output)).decode(),end='')
