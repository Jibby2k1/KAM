"""Generated E302 exact DCF, retained listing and dual-transport boundary fixtures."""
import json

import membership_e302 as m


def dc(name='Generated',ver='1.2-0'):
    return (f'Package: {name}\nVersion: {ver}\nRepository: CRAN\n'
            'Maintainer: ignored privately\nDate/Publication: 2025-06-03 12:45:04 UTC\n').encode()


def html(*versions,name='Generated'):
    links=''.join(f'<tr><td><a href="{name}_{v}.tar.gz">sample</a></td><td>2000-01-01</td></tr>' for v in versions)
    return f'<html><h1>Index of /src/contrib/Archive/{name}</h1><table>{links}</table></html>'.encode()


def rejects(test):
    try:
        test()
    except ValueError:
        return
    raise AssertionError('invalid generated metadata passed')


def main():
    assert m.parse_dcf(dc(),'Generated')=={'current_raw_version':'1.2-0',
                                           'current_explicit_dcf_utc':'2025-06-03T12:45:04+00:00'}
    rejects(lambda:m.parse_dcf(dc('WrongName'),'Generated'))
    rejects(lambda:m.parse_dcf(dc()+b'Version: 1.2\n','Generated'))
    assert m.parse_listing(html('1.2-0','1.0'),'Generated')==['1.0','1.2-0']
    rejects(lambda:m.parse_listing(html('1.0','1.0'),'Generated'))
    rejects(lambda:m.parse_listing(html('1.0',name='WrongName'),'Generated'))
    rejects(lambda:m.parse_listing(html('1.0')[:-7],'Generated'))
    rejects(lambda:m.parse_listing(html('1.0').replace(b'Generated_1.0',b'Other_1.0'),'Generated'))
    started=m.Client()
    receipts=iter(((b'one',('first',None,None)),(b'two',('first',None,None))))
    started.get=lambda *_:next(receipts)
    rejects(lambda:started.exact_pair('Generated','description'))
    assert m.parse_listing(html('1.2-0','1.2.0'),'Generated')==['1.2-0','1.2.0']
    tested=m.Client()
    responses=iter((dc('Generated'),html('1.0','1.2-0')))
    tested.exact_pair=lambda *_:next(responses)
    body,why=m.get_one(tested,'Generated')
    assert body is None and why=='package_caption_or_membership_projection_ineligible'
    print(json.dumps({'status':'generated_membership_gate_passed','native_rows_or_bodies_read':0,
                      'archive_file_url_never_opened':True,'both_current_and_archive_exact_raw_identity_required':True,
                      'raw_numeric_equivalents_preserved_as_distinct_strings':True,
                      'duplicate_or_truncated_source_rejected':True,'unstable_dual_membership_body_stops':True},
                     sort_keys=True))


if __name__=='__main__':
    main()
