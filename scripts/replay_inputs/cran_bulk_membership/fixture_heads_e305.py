"""Generated no-network transport shape checks."""
from email.message import Message
import json

import headers_e305 as stage


def main():
    h=Message()
    h['Content-Length']=str((3<<20)+2)
    h['ETag']='"valid-strong"'
    h['Last-Modified']='Wed, 02 Dec 2026 01:34:03 GMT'
    p=stage.project(h)
    row={'status':200,'exact_url':True,'projection':p}
    assert p['type'] is None and stage.qualified(row,'archive')
    assert not stage.qualified(row,'current')
    assert not stage.qualified({**row,'projection':{**p,'etag':'W/"weak"'}},'archive')
    assert not stage.qualified({**row,'status':302,'exact_url':False},'archive')
    h['Content-Length']='5'
    try:
        stage.project(h)
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate length not rejected')
    print(json.dumps({'status':'bounded_generated_heads_passed','bodies_opened':0,'network_calls':0,
                      'weak_tag_or_bad_framing_not_admitted':True,'missing_mime_does_not_erase_exact_pins':True},sort_keys=True))


if __name__=='__main__':
    main()
