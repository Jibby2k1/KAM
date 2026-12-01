"""Make blind SemEval role views from the previously sealed train-only source witness."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from render_prompt import FIELDS, render

HERE = Path(__file__).resolve().parent
MODES = ('literal','anonymized','identity_only')
ROLES = ('subject','object')
MASK = 'entity'
SOURCE_COUNT_SHA = '3676bb5d8c8591c27317f1571fab4b5ccd77cb415460b75456ee8576b2c8f6df'
CAPACITY_CODE_SHA = '83b26956f0cfea880b2866378fc53059c112452b54b3fc88c238b52595cd71b5'
SELECTION_SHA = '491ccf8b23f28f6f687e86c349294888b440274ab51265d32ed570181d2e38f3'
FAMILY_ROSTER = ('cause-effect','instrument-agency','component-whole','message-topic')
LABEL_FIELDS = {'id','source_id','pair_id','family','property_id','head_first','layout_reversed','asked_role','subject_slot','object_slot','gold_slot'}


def digest(data):
    from hashlib import sha256
    return sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':'))+'\n').encode()


def key(*components):
    return digest(canonical(['kam-semeval-native-role-reader-v1', *components]))


def bytes_pin(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError('Pinned code or source bytes differ')
    return raw


def save(path, data):
    with path.open('xb') as f:
        f.write(data)
    return {'bytes':len(data),'sha256':digest(data)}


def load_lock():
    files = ('reader-protocol.json','role-glossary.json','render_prompt.py','materialize.py')
    given = json.loads((HERE/'execution-lock.json').read_bytes())
    expected = {name:digest((HERE/name).read_bytes()) for name in files}
    if given['pre_materialization_sha256'] != expected:
        raise ValueError('Reader protocol or renderer moved after lock')
    return given


def verbatim(exact, mode):
    if mode == 'literal':
        keep = exact
    elif mode == 'anonymized':
        keep = (exact[0],MASK,exact[2],MASK,exact[4])
    elif mode == 'identity_only':
        keep = ('',exact[1],' ',exact[3],'')
    else:
        raise ValueError('Invalid controlled evidence mode')
    segments, spans = [], []
    for i,part in enumerate(keep):
        if part:
            if i in (1,3):
                spans.append([len(segments),len(segments)+1])
            segments.append(part)
    if len(spans)!=2 or [segments[x] for x,_ in spans] != [keep[1],keep[3]]:
        raise ValueError('Evidence role spans did not project exactly')
    first,second = (span[0] for span in spans)
    reconstructed = (''.join(segments[:first]),segments[first],''.join(segments[first+1:second]),segments[second],''.join(segments[second+1:]))
    if reconstructed != keep:
        raise ValueError('Reader segment projection changed byte-bearing content')
    return segments, spans


def prompt_skeleton(text):
    prefix,begin,tail = text.partition('\nSentence: ')
    _,after,end = tail.partition('\nRelation: ')
    if not begin or not after or '\n' in prefix:
        raise ValueError('Prompt does not delimit the preserved evidence')
    return prefix,end


def tile(exact, source_id, pair_id, family, relation, direction, glossary):
    if direction not in (-1,1):
        raise ValueError('Undefined directed source')
    rows = {mode:[] for mode in MODES}
    portable = {mode:[] for mode in MODES}
    labels = []
    cartesian = list(itertools.product(ROLES,(False,True)))
    for role,reverse in sorted(cartesian,key=lambda item:key('layout',source_id,*item)):
        row_id = key('presentation',source_id,role,reverse)
        relation_gloss = glossary[relation]['relation_gloss']
        if any(f'[Span {name}:' in part for name in ('One','Two') for part in exact):
            raise ValueError('Author text contains a reserved renderer marker')
        for mode in MODES:
            tokens,spans = verbatim(exact,mode)
            choices = list(reversed(spans)) if reverse else spans
            reader = {'id':row_id,'asked_role':role,'candidate_spans':choices,'relation_label':relation,'relation_gloss':relation_gloss,'tokens':tokens}
            text,alignment = render(reader,glossary)
            rows[mode].append(reader)
            portable[mode].append({'prompt':text,'alignment':alignment})
        head = int(direction<0)^int(reverse)
        gold = head ^ int(role=='object')
        label = {'id':row_id,'source_id':source_id,'pair_id':pair_id,'family':family,'property_id':family,
                 'head_first':direction==1,'layout_reversed':reverse,'asked_role':role,'subject_slot':head,'object_slot':1-head,'gold_slot':gold}
        labels.append(label)
        if set(label)!=LABEL_FIELDS or any((item[-1]['alignment']*direction==1)!=(gold==0) for item in portable.values()):
            raise ValueError('Aligned A/B answer sign disagrees with source direction')
    if Counter(label['gold_slot'] for label in labels) != {0:2,1:2} or sorted(view['alignment'] for view in portable['literal'])!=[-1,-1,1,1]:
        raise ValueError('Role questions or layouts are not balanced')
    for cell in zip(*(portable[mode] for mode in MODES),strict=True):
        if len({prompt_skeleton(record['prompt']) for record in cell}) != 1 or len({record['alignment'] for record in cell}) != 1:
            raise ValueError('Outside-evidence prompt or A/B orientation changed between views')
    return rows,labels,portable


def source_rejoin(capacity_code, source_receipt, archive, glossary):
    p = capacity_code.resolve()
    bytes_pin(p,CAPACITY_CODE_SHA)
    if p.name != 'capacity.py':
        raise ValueError('Unexpected source-auditor module path')
    sys.path.insert(0,str(p.parent))
    import capacity as c
    if Path(c.__file__) != p:
        raise ValueError('Loaded capacity code is not the sealed input')
    receipt = json.loads(bytes_pin(source_receipt,SOURCE_COUNT_SHA))
    if not receipt['all_families_qualified'] or receipt['private_selection_commitment_sha256'] != SELECTION_SHA:
        raise ValueError('Train source selection failed qualification')
    train,notice = c.zip_read(archive)
    if digest(train)!=receipt['source']['train_sha256'] or digest(notice)!=receipt['source']['notice_sha256']:
        raise ValueError('Author train or release term bytes have changed')
    with ZipFile(archive) as zip_src:
        for family in c.SCOUT_RELATIONS:
            definition = glossary[family]
            name = c.PREFIX + definition['definition_member']
            members = [entry for entry in zip_src.infolist() if entry.filename == name]
            if len(members)!=1 or not 0 < members[0].file_size <= 120000:
                raise ValueError('Missing unique organizer definition')
            if digest(zip_src.read(members[0]))!=definition['definition_sha256']:
                raise ValueError('Changed organizer glossary definition source')
    rows,_ = c.decode(train)
    components,_ = c.form_components(rows)
    pure = {name:items for name,items in components.items() if len({r.relation for r in items}) == 1}
    pairs = {family:c.pair_relation(pure,family)[1] for family in c.SCOUT_RELATIONS}
    if c.check_witness(pairs,rows,components)!=SELECTION_SHA or not all(len(value)==12 for value in pairs.values()):
        raise ValueError('Inputs do not rejoin to all 48 frozen opposite-direction pairs')
    originals = train.decode('utf-8-sig').splitlines()
    needed = {i for p in pairs.values() for item in p for i in item}
    selected = {row.id:row for row in rows if row.id in needed}
    source, repeated = {}, {}
    for idx,row in selected.items():
        annotated = c.ROW.fullmatch(originals[4*(idx-1)])[2]
        exact = c.TAGS.fullmatch(annotated).groups()
        clean = ''.join(exact)
        if tuple(clean[a:b] for a,b in row.exact_offsets) != (exact[1],exact[3]):
            raise ValueError('Original character boundaries do not recover the published noun spans')
        exterior = [c.words(exact[i]) for i in (0,2,4)]
        repeat = lambda name: any(region[j:j+len(name)]==name for region in exterior for j in range(len(region)-len(name)+1))
        repeated[idx] = sum(repeat(name) for name in row.endpoints)
        source[idx] = (exact, 1 if row.direction==c.A else -1)
    if len(source)!=96:
        raise ValueError('Source extent differs from the registered pair roster')
    return pairs,source,repeated


def build(args):
    lock = load_lock()
    glossary = json.loads((HERE/'role-glossary.json').read_bytes())
    pairs,source,leak = source_rejoin(args.capacity_code,args.source_receipt,args.archive,glossary)
    args.out.mkdir(mode=0o700)
    reader_dir = args.out/'blind'; reader_dir.mkdir(mode=0o700)
    truth_dir = args.out/'truth'; truth_dir.mkdir(mode=0o700)
    commitments, family_stats, families_portable, families_truth = {}, {}, {}, {}
    for relation,bag in pairs.items():
        family = relation.lower()
        roster = {mode:[] for mode in MODES}
        truths, sidecar, repeated = [], [], []
        flatreader = {mode:[] for mode in MODES}
        for pair in sorted(bag,key=lambda v:key('pair-order',*sorted(v))):
            pair_id = key('pair-id',*sorted(pair))
            hidden_order = sorted(pair,key=lambda i:key('source-order',pair_id,i))
            truth = []
            pair_portable = {mode:[] for mode in MODES}
            for idx in hidden_order:
                exact,direction = source[idx]
                repeated.append(leak[idx])
                truth.append(direction)
                rows,labels,portable = tile(exact,key('source-id',idx),pair_id,family,relation,direction,glossary)
                sidecar.extend(labels)
                for mode in MODES:
                    flatreader[mode].extend(rows[mode])
                    pair_portable[mode].append(portable[mode])
            if sorted(truth)!=[-1,1]:
                raise ValueError('Frozen pair does not use opposite source directions')
            truths.append(truth)
            for mode in MODES:
                roster[mode].append(pair_portable[mode])
        if len(sidecar)!=96 or len({label['id'] for label in sidecar})!=96:
            raise ValueError('Rolled-out family is not a 96-presentation bijection')
        for mode in MODES:
            if any(set(row)!=FIELDS for row in flatreader[mode]) or [r['id'] for r in flatreader[mode]] != [r['id'] for r in sidecar]:
                raise ValueError('Blind and grader files fail exact ID scope')
            name=f'reader-{mode}-{family}.jsonl'
            commitments[f'blind/{name}']=save(reader_dir/name,b''.join(map(canonical,flatreader[mode])))
        name=f'labels-{family}.jsonl'
        commitments[f'truth/{name}']=save(truth_dir/name,b''.join(map(canonical,sidecar)))
        families_portable[family] = roster
        families_truth[family] = truths
        family_stats[family] = {'opposite_direction_pairs':len(truths),'independently_matched_sources':24,
                                'presentations_per_mode':len(sidecar),'A_and_B_gold_slots_count':[48,48],
                                'sources_repeating_an_exact_marked_nominal_outside_the_two_spans':sum(x>0 for x in repeated),
                                'marked_nominal_rows_repeated_outside_the_two_spans':sum(repeated)}
    commitments['blind/portable-prompts.json']=save(reader_dir/'portable-prompts.json',canonical(families_portable))
    commitments['truth/portable-directions.json']=save(truth_dir/'portable-directions.json',canonical(families_truth))
    if tuple(families_portable)!=FAMILY_ROSTER or sum(stats['presentations_per_mode'] for stats in family_stats.values())!=384:
        raise ValueError('Final family roster is inconsistent')
    folds = {held:{'fit':[fam for fam in FAMILY_ROSTER if fam not in (held,FAMILY_ROSTER[(i-1)%4])],
                   'development':FAMILY_ROSTER[(i-1)%4],'heldout':held} for i,held in enumerate(FAMILY_ROSTER)}
    receipt = {'source_aggregate_sha256':SOURCE_COUNT_SHA,'archive_sha256':json.loads(args.source_receipt.read_bytes())['source']['archive_sha256'],
               'source_selection_sha256':SELECTION_SHA,'execution_lock_sha256':digest((HERE/'execution-lock.json').read_bytes()),
               'code_and_protocol_sha256':lock['pre_materialization_sha256'],'all_presentations_per_mode':384,'total_modes':list(MODES),
               'official_train_only':True,'official_test_members_opened':False,'models_scored':False,
               'document_ids_available':False,'family_folds_if_fitting':folds,'families':family_stats,
               'commitments_to_private_inputs':commitments,'direction_convention':'positive if role 1 occurs at the earlier marked mention; otherwise negative',
               'alignment_identity':'gold_A iff alignment × direction = +1'}
    final=save(args.out/'reader-receipt.json',canonical(receipt))
    print('Count-only reader commitment',final['sha256'])


def fixture():
    glossary = json.loads((HERE/'role-glossary.json').read_bytes())
    start = ('Wind - ', 'tool', ' is aimed by ', 'two local experts', '; therefore.')
    end = ('', 'two local experts', ' used the ', 'tool', '.')
    for shape,direction in ((start,1),(end,-1)):
        rows, labels, port = tile(shape,'sample','pair','instrument-agency','Instrument-Agency',direction,glossary)
        assert ''.join(rows['literal'][0]['tokens']) == ''.join(shape)
        assert ''.join(rows['anonymized'][0]['tokens']) == shape[0]+MASK+shape[2]+MASK+shape[4]
        assert ''.join(rows['identity_only'][0]['tokens']) == shape[1]+' '+shape[3]
        for idx,label in enumerate(labels):
            positive = direction*port['literal'][idx]['alignment']
            assert label['gold_slot'] == int(positive<0)
    print('Verbatim reconstruction, exact neutral mask, context deletion, both direction signs, role complement, and A/B flip fixtures passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture',action='store_true')
    for name in ('archive','capacity-code','source-receipt','out'):
        parser.add_argument('--'+name,type=Path)
    args = parser.parse_args()
    if args.fixture:
        fixture()
    else:
        build(args)
