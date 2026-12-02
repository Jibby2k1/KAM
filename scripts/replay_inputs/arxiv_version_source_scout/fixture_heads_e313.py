"""No-network arXiv version query route and header privacy fixture."""
from email.message import Message
import json
from urllib.parse import parse_qs,urlparse

import head_metadata_e313 as h


def main():
    fixtures=('math/9901001','2404.01234')
    routes=h.routes(fixtures)
    assert len(routes)==7 and [q[2] for q in routes]==['xml']*5+['html','html']
    q0=parse_qs(urlparse(routes[0][1]).query)
    assert q0['id_list']==[','.join(x+'v1' for x in fixtures)]
    assert parse_qs(urlparse(routes[2][1]).query)['id_list']==[','.join(fixtures)]
    assert parse_qs(urlparse(routes[3][1]).query)['identifier']==['oai:arXiv.org:'+fixtures[0]]
    assert urlparse(routes[-1][1]).path.endswith('v2')
    class Fake:
        status=200
        headers=Message()
        def geturl(self):
            return routes[0][1]
    sample=Fake()
    t=h.receipt(sample,routes[0][1],'xml')
    assert t['length_present'] is False and t['full_strong_etag_present'] is False
    sample.headers['Content-Type']='application/pdf'
    try:
        h.receipt(sample,routes[0][1],'xml')
    except ValueError:
        pass
    else:
        raise AssertionError('PDF renderer passed header checks')
    print(json.dumps({'status':'generated_exact_arxiv_head_route_schema_passed','network_requests':0,
                      'missing_dynamic_validators_distinct_from_document_identity':True,
                      'pdf_media_rejected':True,'explicit_vs_unsuffixed_routes_distinct':True},sort_keys=True))


if __name__=='__main__':
    main()
