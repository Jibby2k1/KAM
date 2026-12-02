"""Six generated transport successes and rejection branches."""
from hashlib import sha256
from io import BytesIO

from acquire_e369 import Stop, body_exact, validate_headers


def reject(func, reason):
    try:
        func()
    except Stop as err:
        assert str(err) == reason
    else:
        raise AssertionError(reason)


date="Wed, 25 Jan 2023 01:31:14 GMT"
base=[("content-type","text/xml"),("last-modified",date),("transfer-encoding","chunked")]
assert validate_headers(200,base,4,date)["transfer-encoding"]=="chunked"
reject(lambda:validate_headers(302,base,4,date),"unexpected_status_no_redirect_followed")
reject(lambda:validate_headers(200,base+[("content-length","4")],4,date),"ambiguous_or_mismatched_framing")
reject(lambda:validate_headers(200,base+[("content-range","bytes 0-0/4")],4,date),"redirect_state_or_range")
reject(lambda:validate_headers(200,base,4,"different"),"publisher_version_metadata_changed")
out=BytesIO()
assert body_exact(BytesIO(b"tool"),4,out,lambda:None)==(4,sha256(b"tool").hexdigest())
assert out.getvalue()==b"tool"
reject(lambda:body_exact(BytesIO(b"abc"),4,BytesIO(),lambda:None),"incomplete_body")
reject(lambda:body_exact(BytesIO(b"abcde"),4,BytesIO(),lambda:None),"excess_body")
print("Generated header, exact-length and incomplete/excess-body fixtures passed.")
