"""Freeze exact source-backed Social IQa native tokenizer views with no labels."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
import sys

from acquire_e350 import digest, enc, seal
from common_e350 import DESIGN, MODES, ORDERS, ROWS, SOURCE, STUDY, auth_wire, capability, census, check_design, check_receipt
from source_boundary import SourceStop, require, seal_json


INSTRUCTION='Choose the answer that best fits the question. Reply with the single letter A, B, or C.'
LETTERS='ABC'
AUTH='owner-local-Social-IQa-label-free-validation-render'


def suffixes(row,encode_tokens):
    context,question,options=row['context'],row['question'],row['options']
    for mode in MODES:
        if mode not in ORDERS:
            stem=f'{context} {question}' if mode=='full' else question
            prefix='Q: '+stem+'\nA:'
            native=encode_tokens(prefix)
            for slot,solution in enumerate(options):
                complete=prefix+' '+solution
                seq=encode_tokens(complete)
                require(seq[:len(native)]==native and len(seq)>len(native),'native_candidate_prefix_tokenization_changed')
                yield mode,slot,seq,len(native),len(solution),complete,None
        else:
            displayed='\n'.join(f'{letter}. {options[which]}' for letter,which in zip(LETTERS,ORDERS[mode],strict=True))
            text='\n\n'.join((INSTRUCTION,'Context:\n'+context,'Question:\n'+question,displayed,'Answer:'))
            native=encode_tokens(text)
            ids=[]
            for letter in LETTERS:
                x=encode_tokens(text+' '+letter)
                require(len(x)==len(native)+1 and x[:-1]==native,'native_letter_is_not_a_stable_single_token')
                ids.append(x[-1])
            yield mode,-1,native,None,None,text,ids


def render(rows,encode_tokens):
    h=sha256()
    wire=[]
    pair=None
    for ordinal,row in enumerate(rows):
        require(type(row) is dict and row.keys()=={'ordinal','context','question','options'} and
                type(row['ordinal']) is int and row['ordinal']==ordinal and type(row['options']) is list and
                len(row['options'])==3 and all(type(v) is str and v.strip() for v in
                (row['context'],row['question'],*row['options'])),'original_Social_IQa_order_or_text_schema_changed')
        for mode,slot,tokens,prefix,chars,text,letters in suffixes(row,encode_tokens):
            if letters is not None:
                require(len(set(letters))==3 and (pair is None or pair==letters),'three_choice_token_ids_not_stable')
                pair=letters
            h.update(enc([ordinal,mode,slot,text]))
            wire.append({'ordinal':ordinal,'mode':mode,'solution':slot,'tokens':tokens,'prefix':prefix,'chars':chars})
    return wire,pair,h.hexdigest()


def run(args):
    check_design()
    root=capability(args.piqa)
    m=import_module('common_e346')
    p=import_module('render_e346')
    require(all(Path(q.__file__).resolve().parent==root for q in (m,p)),'pinned_PIQA_input_module_shadowed')
    inherited=m.source_root(args.e334)
    sys.path.insert(0,str(inherited))
    base=import_module('common_e334')
    require(Path(base.__file__).resolve().parent==inherited,'E334_model_verifier_shadowed')
    require(version('tokenizers')=='0.22.2' and version('transformers')=='5.14.0',
            'local_actual_tokenizer_versions_changed')
    base.verify_tokenizer(args.tokenizer)
    from transformers import AutoTokenizer

    verified=base.decode(base.private_read(args.source/'source.safe.json',10000,SOURCE))
    require(verified['status']=='official_validation_prompt_source_qualified' and
            verified['validation_rows']==ROWS and
            verified['training_members_decompressed']==verified['validation_key_members_decompressed']==0 and
            verified['dataset_official_test_opened'] is False,'owner_prompt_source_is_not_qualified')
    rows=base.decode(base.private_read(args.source/'validation-prompts.owner.json',2*1024*1024,
                                      verified['owner_prompt_only_sha256']))
    require(type(rows) is list and len(rows)==ROWS and
            seal_json([(r['ordinal'],r['context'],r['question'],r['options']) for r in rows])==
            verified['private_native_order_reader_sha256'],'exact_native_order_projection_changed')
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    wire,pair,exact=render(rows,lambda text:p.tokenizer_encoding(tok,text))
    require(all(tok.decode([i],clean_up_tokenization_spaces=False)==' '+letter for i,letter in zip(pair,LETTERS,strict=True)),
            'canonical_three_letter_content_changed')
    raw=enc(wire)
    receipt={'study':STUDY,'protocol_sha256':DESIGN,'source_receipt_sha256':SOURCE,
             'native_rows':ROWS,'scoring_rows':len(wire),'physical_geometry':census(wire),
             'blind_wire_sha256':digest(raw),'tokenizer_files':base.TOKENIZER_FILES,'letter_token_ids':pair,
             'render_check_sha256':exact}
    auth_wire(wire,check_receipt(receipt,base),tok)
    args.output.mkdir(mode=0o700)
    require(seal(args.output/'blind-wire.json',raw)==receipt['blind_wire_sha256'],'local_blind_wire_seal_changed')
    return seal(args.output/'reader-receipt.json',enc(receipt))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('source','tokenizer','piqa','e334','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--authorization',required=True)
    args=cli.parse_args()
    try:
        require(args.authorization==AUTH,'only_exact_label_free_owner_render_is_authorized')
        print(run(args))
    except (SourceStop,ValueError,OSError,TypeError,KeyError,RuntimeError):
        raise SystemExit('Social IQa reader stopped at an input, tokenizer, or source seal.') from None
