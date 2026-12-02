"""Generated inert fixture for nested file.info archive, exact version lists and grouping."""
import gzip
import json
from struct import pack

import bulk_membership_e305 as b
from xdr_filename_projection_e305 import project
from xdr_e299 import Unsupported

BAD=b'\xff\xfetail_private_user'
COLS=('size','mtime','uname','isdir')


def ints(*x):
    return pack('>'+len(x)*'i',*x)


def ch(x):
    buf=x if isinstance(x,bytes) else x.encode()
    return ints(9,len(buf))+buf


def vec(x):
    return ints(16,len(x))+b''.join(map(ch,x))


def attr(name,payload,rest=ints(254)):
    return ints(1026,1)+ch(name)+payload+rest


def base():
    return b'X\n'+ints(3,262914,197888,5)+b'UTF-8'


def frame(rows):
    n=len(rows)
    number=ints(14,n)+b'\xff'*8*n
    mtime=ints(14+512+256,n)+b'\x00'*8*n+attr('class',vec(['POSIXct','POSIXt']))
    opaque=vec([BAD]*n)
    boolean=ints(10,n)+ints(*([0]*n))
    return ints(19+512+256,len(COLS))+number+mtime+opaque+boolean+(
        attr('row.names',vec(rows),attr('names',vec(COLS),attr('class',vec(['data.frame'])))))


def archive(entities):
    return base()+ints(19+512,len(entities))+b''.join(frame(v) for v in entities.values())+attr('names',vec(list(entities)))


def must_fail(f):
    try:
        f()
    except (ValueError,Unsupported):
        return
    raise AssertionError('malformed data was admitted')


def main():
    versions={'Cloud':('Cloud/Cloud_1.0.tar.gz','Cloud/Cloud_1.1-0.tar.gz'),
              'Copper':('Copper/Copper_1.0.tar.gz','Copper/Copper_1.9.tar.gz'),
              'Clover':('Clover/Clover_1.0.tar.gz','Clover/Clover_1.9.tar.gz'),
              'Quartz':('Quartz/Quartz_1.0.tar.gz','Other/Quartz_1.1.tar.gz'),
              'Station':('Station/Station_1.0.tar.gz','Station/Station_1.0.0.tar.gz')}
    now=['Cloud_1.2.tar.gz','Copper_2.0.tar.gz','Clover_2.0.tar.gz',
         'Quartz_2.0.tar.gz','Station_2.1.tar.gz','unrelated_document.txt']
    later,shape=project(gzip.compress(archive(versions)),'archive')
    current,now_shape=project(base()+frame(now),'current')
    assert later==list(versions.items()) and tuple(now)==current
    assert shape['raw_filename_rows']==10 and shape['frames']==5
    assert shape['disallowed_column_values_decoded']==0 and now_shape['frames']==1
    assert b'private_user' not in b.pack(shape)
    cur,old,blocked,census=b.identities(current,later)
    assert census['archive_incomplete_or_invalid_typed_groups']==1
    assert census['current_invalid_filename_rows']==1
    selected,tags=b.shortlist(cur,old,blocked,{'copper'},{'co'})
    allnames=[p for rows in selected.values() for _,p in rows]
    assert len(allnames)==1 and allnames[0] in ('Cloud','Clover')
    assert tags['eligibility_attrition']['raw_duplicate_or_numeric_version_rank_collision']==1
    assert tags['eligibility_attrition']['active_archive_structurally_eligible_package']==2
    assert b.exact_control({'name':'Cloud','current_raw_version':'1.2',
                            'retained_archive_raw_versions':['1.0','1.1-0']},cur,old)==(True,True)
    assert b.exact_control({'name':'Cloud','current_raw_version':'1.2',
                            'retained_archive_raw_versions':['1.0','1.1.0']},cur,old)==(True,False)
    must_fail(lambda:project(base()+frame(now[:-1])+b'junk','current'))
    must_fail(lambda:project(archive(versions)[:-1],'archive'))
    print(json.dumps({'status':'generated_inert_membership_and_family_selection_passed',
                      'archive_generated_frames':5,'native_bodies_opened':0,'metadata_only':True,
                      'invalid_excluded_username_not_decoded':True,
                      'prior_prefix_group_whole_reservation':True,'numeric_alias_rejected':True,
                      'direct_raw_filename_exactness_checked':True,'separate_archive_and_current_fixture':True},
                     sort_keys=True))


if __name__=='__main__':
    main()
