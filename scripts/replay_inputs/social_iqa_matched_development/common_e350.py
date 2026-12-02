"""Frozen numeric representation and scheduling for Social IQa."""
from itertools import permutations, product
from math import isfinite
from pathlib import Path
import sys

from acquire_e350 import STAGE, STUDY, digest, enc
from source_boundary import AUTHOR, require


DESIGN = '82389e4c92e0e3671cac72205dc240a182a4f05fbed137e21af08bac94d2df96'
SOURCE = 'c58c7d3d3926e5ce00ddcc54a4df8e6db1d1b66dda986d4f2138925759fc0ae6'
PIQA_STAGE = '63630fddd23451fc0627464ad5bb3f5ab89bd7ce626cdc6bfbb72b0ade0567d3'
CONT = ('full','hide-context')
ORDERS = {f'letter-{"".join(map(str,p))}':p for p in permutations(range(3))}
MODES = (*CONT,*ORDERS)
ROWS, BATCH = AUTHOR.validation_rows, 8
WIDTHS = (64,128,256,512,1024,2048,4096)


def capability(piqa):
    parent=Path(piqa).resolve()
    raw=(parent/'E346_READER.sha256').read_bytes()
    require(digest(raw)==PIQA_STAGE,'exact_numeric_PIQA_parent_stage_changed')
    for line in raw.decode('utf-8').splitlines():
        pin,name=line.split(maxsplit=1)
        path=parent/name
        require(path.resolve().parent==parent and path.is_file() and digest(path.read_bytes())==pin,
                'pinned_PIQA_parent_file_changed')
    sys.path.insert(0,str(parent))
    return parent


def check_design():
    root=Path(__file__).resolve().parent
    require(digest((root/'READER_E350.md').read_bytes())==DESIGN and
            digest((root/'STAGE.sha256').read_bytes())==STAGE,'frozen_Social_IQa_protocol_changed')


def coordinates(rows=ROWS):
    return [(i,mode,slot) for i in range(rows) for mode in MODES for slot in (range(3) if mode in CONT else (-1,))]


def bucket(n):
    require(type(n) is int and 0<n<4096,'original_Social_IQa_context_out_of_range')
    return next(w for w in WIDTHS if n<=w)


def lanes(wire):
    result={key:[] for key in product(MODES,WIDTHS)}
    for row in wire:
        result[(row['mode'],bucket(len(row['tokens'])))].append(row)
    for group in result.values():
        group.sort(key=lambda r:(len(r['tokens']),r['ordinal'],r['solution']))
    return result


def census(wire):
    result=[]
    for (mode,width),group in lanes(wire).items():
        n=len(group)
        count=(n+BATCH-1)//BATCH
        max_span=max((len(r['tokens'])-r['prefix'] for r in group),default=0) if mode in CONT else 0
        result.append({'mode':mode,'width':width,'rows':n,'batches':count,'fillers':BATCH*count-n,
                       'maximum_solution_span':max_span})
    return result


def batches(wire):
    for (mode,width),group in lanes(wire).items():
        for j in range(0,len(group),BATCH):
            real=group[j:j+BATCH]
            yield mode,width,real,real+[real[0]]*(BATCH-len(real))


def check_receipt(receipt, base):
    names={'study','protocol_sha256','source_receipt_sha256','native_rows','scoring_rows','physical_geometry',
           'blind_wire_sha256','tokenizer_files','letter_token_ids','render_check_sha256'}
    require(type(receipt) is dict and receipt.keys()==names and
            receipt['study']==STUDY and receipt['protocol_sha256']==DESIGN and
            receipt['source_receipt_sha256']==SOURCE and receipt['native_rows']==ROWS and
            receipt['scoring_rows']==len(coordinates()) and receipt['tokenizer_files']==base.TOKENIZER_FILES and
            all(base.ishash(receipt[k]) for k in ('blind_wire_sha256','render_check_sha256')),
            'canonical_Social_IQa_input_receipt_changed')
    cells=receipt['physical_geometry']
    require(type(cells) is list and len(cells)==len(MODES)*len(WIDTHS),'frozen_physical_geometry_count_changed')
    for r,key in zip(cells,product(MODES,WIDTHS),strict=True):
        require(type(r) is dict and r.keys()=={'mode','width','rows','batches','fillers','maximum_solution_span'} and
                (r['mode'],r['width'])==key and all(type(r[k]) is int and r[k]>=0 for k in
                ('width','rows','batches','fillers','maximum_solution_span')) and
                r['batches']==(r['rows']+BATCH-1)//BATCH and r['fillers']==r['batches']*BATCH-r['rows'] and
                (r['maximum_solution_span']>0)==(r['rows']>0 and r['mode'] in CONT) and
                r['maximum_solution_span']<r['width'],'invalid_Social_IQa_physical_geometry')
    for mode in MODES:
        require(sum(r['rows'] for r in cells if r['mode']==mode)==(3*ROWS if mode in CONT else ROWS),
                'native_view_denominator_changed')
    letters=receipt['letter_token_ids']
    require(type(letters) is list and len(letters)==3 and len(set(letters))==3 and all(
                type(x) is int and 0<=x<128256 for x in letters),'bad_token_registry_for_three_choices')
    return receipt


def auth_wire(wire,receipt,tok=None):
    coords=coordinates()
    require(type(wire) is list and len(wire)==len(coords),'native_Social_IQa_wire_row_count_changed')
    if tok is None:
        specials,limit=set(),128256
    else:
        specials,limit=set(tok.all_special_ids),len(tok)
    for r,idx in zip(wire,coords,strict=True):
        require(type(r) is dict and r.keys()=={'ordinal','mode','solution','tokens','prefix','chars'} and
                (r['ordinal'],r['mode'],r['solution'])==idx and type(r['ordinal']) is int and
                type(r['solution']) is int and type(r['tokens']) is list and 0<len(r['tokens'])<4096 and
                all(type(v) is int and 0<=v<limit and v not in specials for v in r['tokens']),
                'invalid_or_misordered_numeric_Social_IQa_row')
        if r['mode'] in CONT:
            require(type(r['prefix']) is int and 0<r['prefix']<len(r['tokens']) and
                    type(r['chars']) is int and 0<r['chars']<=8192,'unregistered_Social_IQa_suffix_span')
        else:
            require(r['prefix'] is None and r['chars'] is None,'answer_letter_contains_continuation_metadata')
    require(census(wire)==receipt['physical_geometry'],'numeric_Social_IQa_width_census_changed')
    return wire


def positive(n):
    try:
        return type(n) in (float,int) and isfinite(n) and n>0
    except OverflowError:
        return False
