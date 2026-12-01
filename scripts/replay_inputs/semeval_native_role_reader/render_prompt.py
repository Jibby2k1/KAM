"""Render one SemEval binary role question from a gold-free reader row."""
MARKERS = ('Span One', 'Span Two')
FIELDS = {'id','asked_role','candidate_spans','relation_label','relation_gloss','tokens'}


def render(reader, glossary):
    if set(reader) != FIELDS or reader['asked_role'] not in ('subject','object'):
        raise ValueError('Unexpected blind reader schema')
    role = int(reader['asked_role']=='object')
    relation = reader['relation_label']
    spec = glossary[relation]
    if reader['relation_gloss'] != spec['relation_gloss']:
        raise ValueError('Reader row has the wrong independently fixed glossary')
    chunks = reader['tokens']
    choices = list(map(tuple,reader['candidate_spans']))
    order = sorted(choices)
    if len(order)!=2 or not (0<=order[0][0]<order[0][1]<=order[1][0]<order[1][1]<=len(chunks)):
        raise ValueError('Marked surface intervals must be ordered and disjoint')
    body, last = [], 0
    for marker,(start,stop) in zip(MARKERS,order,strict=True):
        body += chunks[last:start]
        body += [f'[{marker}: {"".join(chunks[start:stop])}]']
        last = stop
    body += chunks[last:]
    labels = [MARKERS[order.index(span)] for span in choices]
    user = ('Find the marked mention that fills a role in the given directed relation. '
        'The subject is where the relation starts. The object is what the relation points to.\n'
        f'Sentence: {"".join(body)}\n'
        f'Relation: {relation}. {reader["relation_gloss"]}\n'
        f'Which marked mention denotes {spec["role_names"][role]}?\n'
        f'A. {labels[0]}\nB. {labels[1]}\nAnswer with exactly A or B.')
    alignment = (1 if choices[0] == order[0] else -1) * (1 if role == 0 else -1)
    return user,alignment
