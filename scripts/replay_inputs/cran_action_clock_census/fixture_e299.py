"""Generated privacy, clock, compression, and exact header canaries."""

import bz2
from datetime import timedelta
from email.message import Message
import gzip
from io import BytesIO
import json
import lzma
from struct import pack

import acquire_e299 as a
import action_census_e299 as c
import xdr_e299 as x

KEYS=('User','Version','Package','Action','Date','Time')
PROTECTED=b'\xff\x80cannot-decode-protected-generated-operator'
ROWS=(
    (PROTECTED,'1.0','GeneratedA','publish','2024-12-01','12:00:00'),
    (PROTECTED,'1.1','GeneratedA','publish','2025-01-01','01:00:00'),
    (PROTECTED,'1.1','GeneratedA','publish','2025-01-02','12:30:00 +0100'),
    (PROTECTED,'1.1','GeneratedA','publish','2025-01-02','11:30:00Z'),
    (PROTECTED,'1.1.0','GeneratedA','publish','2025-02-01','12:30'),
    (PROTECTED,None,'GeneratedB','publish','2025-04-01','12:30:00'),
    (PROTECTED,'?', 'GeneratedB','publish','2025-04-01','11:30:00'),
    (PROTECTED,'1.1','GeneratedA','archive','2025-05-10','00:00:00'),
    (PROTECTED,'1.0','GeneratedA','remove','2025-07-03','14:00:00'),
    (PROTECTED,'1.0','GeneratedB','publish','2025-12-01','25:00:00'),
    (PROTECTED,'1.0','GeneratedB','publish','2025-12-01','15:00:01 GMT'),
)


def i(*words):
    return pack('>'+str(len(words))+'i',*words)


def char(s):
    if s is None:
        return i(9,-1)
    buf=s if isinstance(s,bytes) else s.encode()
    return i(9,len(buf))+buf


def vec(values):
    return i(16,len(values))+b''.join(map(char,values))


def field(name,content,rest=i(254)):
    return i(1026,1)+char(name)+content+rest


def header(version):
    r=b'X\n'+i(version,262914,197888)
    return r+i(5)+b'UTF-8' if version==3 else r


def encode_df(cols,rows):
    return (header(3)+i(19+512+256,len(cols))+b''.join(vec(group) for group in zip(*rows,strict=True))+
            field('names',vec(cols),field('class',vec(('data.frame',)),field('row.names',i(13,2,-2**31,-len(rows))))))


def encode_matrix(cols,rows):
    return (header(2)+i(16+512,len(cols)*len(rows))+
            b''.join(char(value) for group in zip(*rows,strict=True) for value in group)+
            field('dim',i(13,2,len(rows),len(cols)),field('dimnames',i(19,2,254)+vec(cols))))


def reject(f,which):
    try:
        f()
    except which:
        return
    raise AssertionError('invalid generated sample admitted')


def main():
    reports=[]
    df=encode_df(KEYS,ROWS)
    matrix=encode_matrix(KEYS,ROWS)
    for raw in (df,gzip.compress(df),xz(df),bz2.compress(matrix)):
        answer=c.project(raw)
        assert answer['user_column_present_and_skipped_without_decoding'] is True
        assert answer['rows']==11 and answer['action_counts']=={'publish':9,'archive':1,'remove':1}
        assert answer['publish_identity_counts']['direct_typed_identity_rows']==7
        assert answer['publish_identity_counts']['missing_version_rows']==1
        assert answer['publish_identity_counts']['invalid_version_rows']==1
        assert answer['typed_raw_versions_with_multiple_distinct_usable_clock_observations']==1
        assert answer['typed_publish_rows_repeating_exact_usable_observation']==1
        assert answer['numeric_version_keys_with_multiple_raw_spellings']==1
        assert answer['typed_packages_with_two_or_more_numeric_versions']==1
        assert answer['typed_raw_versions_with_both_valid_and_invalid_clocks']==1
        assert answer['native_clock_states_publish_rows']=={'civil_no_offset':5,'explicit_offset':3,'invalid_or_missing':1}
        first=answer['eligible_event_clock_bounds_by_cutoff']['2025-01-01']
        assert first=={'definitely_at_or_before':1,'intersects_uncertain_boundary':1,'definitely_after':4}
        assert answer['qualified_cutoff_pairs']==0
        assert b'cannot-decode-protected' not in a.packed(answer)
        reports.append(answer)
    for report in reports[1:]:
        assert report['publish_inside_2025_windows']==reports[0]['publish_inside_2025_windows']
    assert c.clock('2025-01-01','00:00').upper-c.clock('2025-01-01','00:00').lower==timedelta(hours=26,seconds=59,microseconds=999999)
    assert c.relation(c.clock('2025-01-01','00:00:00Z'),c.CUTS[0])=='definitely_at_or_before'
    assert c.relation(c.clock('2025-01-01','00:00Z'),c.CUTS[0])=='intersects_uncertain_boundary'
    assert c.clock('2025-01-01','00:00:00+14:01') is None
    reject(lambda:c.project(df[:-1]),x.Unsupported)
    reject(lambda:c.project(gzip.compress(df)+gzip.compress(df)),x.Unsupported)
    removed=encode_df(KEYS[:-1],[row[:-1] for row in ROWS])
    reject(lambda:c.project(removed),x.Unsupported)

    want=a.Expect(4,'"fixed"','Wed, 02 Dec 2026 01:34:03 GMT')
    class Generated:
        status=200
        headers=Message()
        def geturl(self):
            return a.URL
    made=Generated()
    made.headers['ETag']=want.etag
    made.headers['Last-Modified']=want.last_modified
    assert a.admit(made,want)['content_type_header_present'] is False
    made.headers['Content-Length']='5'
    reject(lambda:a.admit(made,want),a.Stop)
    rec={'body_bytes':0}
    assert a.body_exact(BytesIO(b'abcd'),4,rec)==b'abcd' and rec['body_bytes']==4
    reject(lambda:a.body_exact(BytesIO(b'abcdefghijk'),4,{'body_bytes':0}),a.Stop)
    reject(lambda:a.body_exact(BytesIO(b'ab'),4,{'body_bytes':0}),a.Stop)
    print(json.dumps({'status':'generated_privacy_clock_transport_canaries_passed','generated_rows':11,
                      'supported_table_views':len(reports),'native_or_official_body_reads':0,
                      'invalid_UTF8_in_User_never_decoded':True,
                      'normalized_clock_repeat_and_conflicts_checked':True,
                      'equality_minute_and_offset_boundaries_checked':True,
                      'body_stream_length_and_header_disagreement_rejected':True},sort_keys=True))


def xz(data):
    return lzma.compress(data)


if __name__=='__main__':
    main()
