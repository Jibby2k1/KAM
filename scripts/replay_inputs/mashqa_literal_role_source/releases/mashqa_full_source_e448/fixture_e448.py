"""Generated role envelopes with deliberately mismatched publisher counts."""
from json import dumps
from e448 import source_projection

qa={'question':'Which?', 'id':'q','url':'quote } "', 'answers':[{'answer_starts':[[0,3]]}], 'is_impossible':False}
doc={'context':'One Two', 'sent_starts':[[0,3],[4,3]], 'qas':[qa]}
root={'data':[{'title':' EXAMPLE','paragraphs':[doc]}]}
answer=source_projection(dumps(root).encode(),'test')
assert answer['questions']==answer['contexts']==answer['entries']==answer['unique_normalized_titles']==1
assert not answer['exact_paper_questions'] and answer['invalid_original_sentence_inventories']==0
assert answer['independent_structural_key_counts']['url']==1
assert answer['metadata_presence_by_scope']=={'level_2_title':1}
print('Generated source envelope and held-value elision: pass')
