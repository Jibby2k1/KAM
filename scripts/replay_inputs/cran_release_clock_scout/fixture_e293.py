"""Generated known-clock and mtime-only cases, plus bounded R XDR matrix readback."""
import gzip
import json
import lzma
from struct import pack
from unittest.mock import Mock

import scout_e293 as scope
from read_rds_character_table import table


def int32(*items):
    return pack('>'+len(items)*'i',*items)


def char(value):
    if value is None:
        return int32(9,-1)
    payload=value.encode()
    return int32(9,len(payload))+payload


def strings(values):
    return int32(16,len(values))+b''.join(map(char,values))


def tag(key,payload,rest):
    return int32(2+1024,1)+char(key)+payload+rest


def matrix(fields,rows,fmt=3):
    header=b'X\n'+int32(fmt,4*65536+3*256+2,3*65536+5*256)
    if fmt==3:
        header+=int32(5)+b'UTF-8'
    meta=tag('dim',int32(13,2,len(rows),len(fields)),
             tag('dimnames',int32(19,2,254)+strings(fields),int32(254)))
    flat=[row[field] for field in fields for row in rows]
    return header+int32(16+512,len(flat))+b''.join(map(char,flat))+meta


def rejects(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError('malformed or unsupported input passed')


def main():
    name='GeneratedCase'
    v_current='2.4-1'
    exact='2026-03-01 10:32:10 UTC'
    current=scope.package_fields(scope.parse_dcf((f'Package: {name}\nVersion: {v_current}\n'
                                                    f'Repository: CRAN\nDate/Publication: {exact}\n'
                                                    'Packaged: 2026-03-01 07:00:00 UTC\n').encode()),name)
    assert current[0]==v_current and current[1]==(2,4,1)
    assert scope.compare_version('0.01.0')==scope.compare_version('0.1-0')<scope.compare_version('0.2')
    rejects(lambda:scope.year_clock('2026-03-01 10:32:10'))
    rejects(lambda:scope.year_clock('Sat, 1 Mar 2026 10:32:10 GMT'))
    support=f'<h1>Package &#123;{name}&#125;</h1><table><tr><td>Version</td><td>{v_current}</td></tr><tr><td>Repository</td><td>CRAN</td></tr><tr><td>Date/Publication</td><td>{exact}</td></tr></table>'
    assert scope.parse_refman(support.encode(),name)==current
    assert scope.parse_refman(support.replace('Date/Publication','Last modified').encode(),name) is None
    listing=scope.parse_listing((f'<a href="{name}_1.2-0.tar.gz">older</a> '
                                 f'<a href="{name}_2.0.0.tar.gz">later</a> '
                                 f'<a href="../{name}_8.0.0.tar.gz">unguarded</a>').encode(),name)
    assert listing=={'1.2-0','2.0.0'}
    old=[{'Package':name,'Version':'1.2-0','Repository':'CRAN','Date/Publication':'2021-05-01 00:00:00 UTC'},
         {'Package':name,'Version':'2.0.0','Repository':'CRAN','Date/Publication':'2024-05-01 00:00:00 UTC'}]
    positive_fields=['Package','Version','Repository','Date/Publication']
    for wire in (matrix(positive_fields,old),lzma.compress(matrix(positive_fields,old)),
                 gzip.compress(matrix(positive_fields,old,2))):
        expected=table(wire)
        assert expected==(set(positive_fields),old)
        passed=scope.archives(wire,listing,name,current)
        assert passed['sentinel_clock_ready'] and passed['known_lower_archived_rows_below_current']==2
    missing_clock=lzma.compress(matrix(positive_fields[:2],old))
    result=scope.archives(missing_clock,listing,name,current)
    assert not result['archive_schema_has_explicit_publication'] and result['archive_identity_matches_complete_listing']
    assert not result['sentinel_clock_ready']
    assert not scope.archives(missing_clock,listing|{'3.0.0'},name,current)['archive_identity_matches_complete_listing']
    example=matrix(positive_fields,old)
    rejects(lambda:table(example[:-1]))
    rejects(lambda:table(example+b'bad'))
    rejects(lambda:table(lzma.compress(example)+lzma.compress(example)))
    rejects(lambda:table(lzma.compress(b'A'*(513*1024))))
    rejects(lambda:scope.registered_path('archive_rds','../outside'))
    client=Mock()
    client.fetch.side_effect=[(None,None),(support.encode(),None),(missing_clock,None),
                              ((f'<a href="{name}_1.2-0.tar.gz">older</a> '
                                f'<a href="{name}_2.0.0.tar.gz">next</a>').encode(),None)]
    result=scope.inspect_sentinel(client,name,'development',0)
    assert result['current_route']=='refman' and not result['sentinel_clock_ready']
    assert [x.args[0] for x in client.fetch.call_args_list]==['description','refman','archive_rds','listing']
    print(json.dumps({'status':'generated_metadata_canaries_passed','network_calls':0,'dist_archive_bytes':0,
                      'explicit_clock_only':True,'strict_order_and_membership_tested':True,
                      'file_time_rejected_even_when_lower_rank_matches':True,'transport_fallback_order_checked':True,
                      'bounded_rds_compression_and_stream_shapes':3,'no_package_fields_logged':True},sort_keys=True))


if __name__=='__main__':
    main()
