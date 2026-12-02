"""Read just headers from two formally advertised narrower Fed vintage files."""
from argparse import ArgumentParser
from pathlib import Path
import re

from capture_metadata import HERE, Official, digest, href, html, need, read, tidy, write


def run(previous, output):
    root=read(HERE/'metadata-plan.json')
    prior=read(HERE/'captured-metadata-v2/receipt.json')
    extended=read(previous/'receipt.json')
    need(digest((HERE/'captured-metadata-v2/receipt.json').read_bytes())==extended['previous_transport_receipt_sha256'],
         'receipt order differs')
    client=Official(root)
    client.cases=prior['transport_requests']+extended['additional_requests']
    client.bytes=extended['total_metadata_bytes']
    need(len(client.cases)==38 and not extended['errors'],'wrong published metadata request budget')
    errors={}
    results={}
    for day,row in extended['narrow_archive_overhead_probes'].items():
        if client.blocked:
            break
        raw=(previous/(day+'-narrow-catalog.html')).read_bytes()
        need(digest(raw)==row['catalog_sha256'],'catalog bytes changed')
        doc=html(raw)
        links=[href(row['catalog_url'],a['href']) for a in doc.select('a[href]')
               if tidy(a.get_text(' ',strip=True))=='Seasonally Adjusted']
        need(len(links)==1 and links[0].endswith('/ipdisk/ip_sa.txt'),'missing unique exact SA data route')
        try:
            val=client.request(day+'-narrow-SA-HEAD',links[0],'native-head',day,'HEAD')
            results[day]={'source_catalog_url':row['catalog_url'],'source_catalog_sha256':row['catalog_sha256'],
                 'native_edition':val,'latest_reference_label_present':bool(re.search(r'to [A-Za-z]+ 20\d{2}',doc.get_text(' ',strip=True)))}
        except (ValueError,TimeoutError) as err:
            errors[day]=str(err)
    write(output,{'total_metadata_requests':len(client.cases),'total_metadata_bytes':client.bytes,
       'inputs_sha256':{'main':digest((HERE/'captured-metadata-v2/receipt.json').read_bytes()),'supplement':digest((previous/'receipt.json').read_bytes())},
       'additional_requests':client.cases[38:],'narrow_exact_sa_bodyless_receipts':results,'native_value_bodies_opened':0,'errors':errors})


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.previous,a.output)
