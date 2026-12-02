"""Generated E295 metadata admission cases, no request paths executed."""
from email.message import Message
import json

import headers_e295 as stage


def report(tag='"f67385de-qualified"'):
    fields=Message()
    for k,v in {'Content-Type':'text/plain','Content-Length':'2097152','ETag':tag,
                'Last-Modified':'Tue, 01 Dec 2026 09:00:00 GMT'}.items():
        fields[k]=v
    return {'status':200,'exact_url':True,'headers':stage.header_subset(fields)}


def main():
    base=report()
    assert stage.status([base,dict(base)])
    assert not stage.status([base,report('"other"')])
    assert not stage.status([base,report('W/"weak"')])
    assert not stage.status([base,{'status':302,'exact_url':False}])
    for change in ({'length':None},{'length':str(stage.MAX_SIZE+1)},{'encoding':'gzip'},
                   {'etag':None},{'last_modified':None},{'last_modified':'17:00'},{'mime':None}):
        bad={**base,'headers':{**base['headers'],**change}}
        assert not stage.status([bad,bad])
    print(json.dumps({'status':'preflight_header_canaries_passed','live_requests':0,'body_calls':0,
                      'duplicate_or_weak_headers_fail_closed':True,'policy_cap_and_no_encoding_checked':True},sort_keys=True))


if __name__=='__main__':
    main()
