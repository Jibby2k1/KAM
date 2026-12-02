"""Prespecified generated-only URL and strict component tests."""
from release_capacity import make_groups,pairs,url_key,projected_documents
from count_mashqa_e443 import Document,Question

assert url_key('https://www.webmd.com/ABC?mode=x#view')==('webmd.com','/ABC','mode=x')
assert url_key('http://WEBMD.com:80/ABC?mode=x')==('webmd.com','/ABC','mode=x')
for invalid in ('https://webmd.com.evil/','//webmd.com/','https://x@webmd.com/','https://webmd.com:80/a','https://webmd.com/ x'):
    assert url_key(invalid) is None

payload={'data':[{'paragraphs':[{'context':'Example.', 'sent_starts':[[0,8]], 'qas':[]}]}]}
for role in ('train','development','test'):
    assert projected_documents(payload,role)[0].role==role

def doc(role,idx,word):
    chunks=tuple(f'{word}{i:02d}.' for i in range(6))
    exact=''.join(chunks)
    spans=tuple((i*len(chunks[0]),len(chunks[0])) for i in range(6))
    qs=(Question(('str',f'{word}x'),f'{word} first?',frozenset({0,1}),'mapped_answer','literal_join'),
        Question(('str',f'{word}y'),f'{word} second?',frozenset({2}),'mapped_answer','literal_join'))
    return Document(role,idx,None,exact,spans,chunks,qs)

rows=[doc('train',0,'aaa'),doc('test',0,'bbb'),doc('test',1,'ccc'),doc('test',2,'ddd')]
shared={('webmd.com','/ABC','')}
groups,receipt=make_groups(rows,['ta','tb','same','same'],[shared,shared,set(),set()])
assert receipt['all_components']==2 and receipt['component_merges']=={'title_component_merges':1,'qa_url_component_merges':1}
assert receipt['component_role_counts']=={'test+train':1,'test':1}
result=pairs(rows,groups)
assert result['held_strict_clean_components']==1
assert result['held_support_union_profile']=={'union_3':1,'both_multi_sentence':0,'union_fits_at_3':1,'union_fits_at_5':1}
assert result['capacity_passed'] is False
print('Generated URL and native inventory role-merge/capacity fixture passed')
