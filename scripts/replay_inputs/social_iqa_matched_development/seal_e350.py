"""Authorize complete Social IQa scoring by replaying the seven independent model receipts."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import sys

from acquire_e350 import digest, enc, seal
from common_e350 import __file__ as reader_source_file
from common_e350 import CONT, DESIGN, ROWS, SOURCE, STUDY, auth_wire, capability, check_design, check_receipt, coordinates
from read_e350 import RECEIPT_PIN
from source_boundary import SourceStop, require


PIQA_AUDIT_PIN='cb8e8ed9dd1b4ae3f3822bcf4b198e1727fc163bc6d75cc0655f4f88b3ce24aa'
STAT='933605457c06d7e3631e1bbc32cdbce75e74ae90c6fb265ed0bb9f3f72b9cdad'


def inherited(args):
    capability(args.piqa)
    audit=args.piqa_audit.resolve()
    raw=(audit/'E346_AUDIT.sha256').read_bytes()
    require(digest(raw)==PIQA_AUDIT_PIN,'frozen_PIQA_audit_inventory_changed')
    for line in raw.decode('utf-8').splitlines():
        pin,name=line.split(maxsplit=1)
        p=audit/name
        require(p.resolve().parent==audit and digest(p.read_bytes())==pin,'prior_audit_code_changed')
    sys.path.insert(0,str(audit))
    previous=import_module('seal_e346')
    require(Path(previous.__file__).resolve().parent==audit,'prior_audit_module_shadowed')
    return previous


def extents(wire):
    chars=[[None,None,None] for _ in range(ROWS)]
    toks={m:[[None,None,None] for _ in range(ROWS)] for m in CONT}
    for row in wire:
        mode,i,j=row['mode'],row['ordinal'],row['solution']
        if mode in CONT:
            c, span=row['chars'],len(row['tokens'])-row['prefix']
            require(chars[i][j] in (None,c),'same_candidate_character_count_changes_with_context')
            chars[i][j]=c
            toks[mode][i][j]=span
    return chars,toks


def wash_predictions(item,binding,registry,admit_pin,receipt,geom,chars,toks,base,prior):
    require(prior.same_binding(item,prior.PREDICTIONS,binding) and item['status']=='complete' and
            item['admission_sha256']==admit_pin and item['source_wire_sha256']==receipt['blind_wire_sha256'] and
            item['letter_token_ids']==receipt['letter_token_ids'] and
            item['base_checkpoint_registry_sha256']==base.CHECKPOINT_REGISTRY_PIN and
            item['adapter_sha256']==registry['adapter_sha256'] and
            item[prior.ADAPTER_HASH]==digest(registry['model_fingerprints'].encode()) and
            prior.good_memory(item['memory']) and prior.positive(item['application_s']) and
            item['application_s']<=prior.APP_MAX,'frozen_model_identity_or_application_envelope_changed')
    timers=item['width_timing']
    require(type(timers) is list and len(timers)==len(geom),'independent_timer_roster_changed')
    duration=0.
    for record,key in zip(timers,geom,strict=True):
        mode,width,n=key
        require(type(record) is dict and record.keys()=={'mode','width','seconds','first_native_batch_repeat_exact'} and
                record['mode']==mode and type(record['width']) is int and record['width']==width and
                record['first_native_batch_repeat_exact'] is True and type(record['seconds']) is list and
                len(record['seconds'])==n and all(prior.positive(t) for t in record['seconds']),
                'synchronized_batch_clock_or_native_repeat_changed')
        duration+=sum(record['seconds'])
    require(duration<=item['application_s'],'sum_of_batch_clocks_exceeds_Social_IQa_application')
    output=item['rows']
    coords=coordinates()
    require(type(output) is list and len(output)==len(coords),'complete_Social_IQa_row_count_required')
    for row,key in zip(output,coords,strict=True):
        i,m,j=key
        require(type(row) is dict and (row.get('ordinal'),row.get('mode'),row.get('solution'))==key and
                type(row['ordinal']) is int and type(row['solution']) is int,'native_score_coordinate_changed')
        if m in CONT:
            require(row.keys()==prior.BASE_ROW|{'chars','target_tokens','logprob_sum'} and
                    type(row['chars']) is int and type(row['target_tokens']) is int and
                    row['chars']==chars[i][j] and row['target_tokens']==toks[m][i][j] and
                    prior.typed_float(row['logprob_sum']) and row['logprob_sum']<=0.,'invalid_conditional_likelihood')
        else:
            require(row.keys()==prior.BASE_ROW|{'logits'} and type(row['logits']) is list and
                    len(row['logits'])==3 and all(prior.typed_float(v,bf16=True) for v in row['logits']),
                    'wrong_or_non_BF16_candidate_logits')
    return output,duration


def qualify(args):
    check_design()
    require(digest((Path(reader_source_file).resolve().parent/'STATISTICS_E350.md').read_bytes())==STAT,
            'predeclared_grouped_uncertainty_clarification_changed')
    prior=inherited(args)
    base=prior.base_module(args.e334)
    engine=base.verify_parent(args.e314)
    registry=base.decode((engine/'engine'/'checkpoints.json').read_bytes())['models']
    require(registry.keys()==set(prior.CHECKPOINTS),'physical_checkpoint_registry_roster_changed')
    prior.private_dir(args.inference)
    require({f.name for f in args.inference.iterdir()}=={'reader-receipt.json','blind-wire.json'},
            'sealed_inference_inputs_include_other_files')
    receipt,_=prior.read_doc(args.inference/'reader-receipt.json',64000,RECEIPT_PIN)
    check_receipt(receipt,base)
    wire,_=prior.read_doc(args.inference/'blind-wire.json',64*1024*1024,receipt['blind_wire_sha256'])
    native=auth_wire(wire,receipt)
    chars,tokens=extents(native)
    expected=[(r['mode'],r['width'],r['batches']) for r in receipt['physical_geometry'] if r['batches']]
    prior.private_dir(args.results)
    require({f.name for f in args.results.iterdir()}=={f'run-{i:02d}' for i in range(len(prior.CHECKPOINTS))},
            'need_all_seven_reader_directory_receipts')
    exact=[]
    reports=[]
    for i,key in enumerate(prior.CHECKPOINTS):
        folder=args.results/f'run-{i:02d}'
        prior.private_dir(folder)
        require({f.name for f in folder.iterdir()}==prior.RUN_FILES,'checkpoint_terminal_file_roster_changed')
        binding={'study':STUDY,'protocol_sha256':DESIGN,'source_receipt_sha256':SOURCE,
                 'reader_receipt_sha256':RECEIPT_PIN,'slot':i,'model_key':key}
        terminal,tpin=prior.read_doc(folder/'terminal.json',6000)
        require(prior.same_binding(terminal,prior.TERMINAL,binding) and terminal['status']=='complete' and
                terminal['gold_accessed'] is False and type(terminal['responses']) is int and
                terminal['responses']==receipt['scoring_rows'] and
                all(base.ishash(terminal[f]) for f in ('admission_sha256','predictions_sha256')),
                'frozen_model_has_no_complete_blind_terminal')
        admission,apin=prior.read_doc(folder/'admission.json',64000,terminal['admission_sha256'])
        prior.wash_admission(admission,binding,expected)
        prediction,ppin=prior.read_doc(folder/'predictions.json',6*1024*1024,terminal['predictions_sha256'])
        rows,elapsed=wash_predictions(prediction,binding,registry[key],apin,receipt,expected,chars,tokens,base,prior)
        exact.append(rows)
        reports.append({'slot':i,'model_key':key,'admission_sha256':apin,'predictions_sha256':ppin,
                        'terminal_sha256':tpin,'adapter_sha256':prediction['adapter_sha256'],
                        prior.ADAPTER_HASH:prediction[prior.ADAPTER_HASH],'application_s':prediction['application_s'],
                        'maximum_generated_reference_delta':max(c['reference_max_delta'] for c in admission['cells']),
                        'measured_batches_s':elapsed,'memory':prediction['memory'],'projected_s':admission['projected_s'],
                        'physical_numerical_and_no_early_wire_gates_passed':True})
    summary={'study':STUDY,'protocol_sha256':DESIGN,'grouped_statistics_clarification_sha256':STAT,
             'official_source_receipt_sha256':SOURCE,'reader_receipt_sha256':RECEIPT_PIN,
             'status':'all_seven_Social_IQa_readers_independently_sealed',
             'fully_matched_readers':len(reports),'native_rows':ROWS,'scores_per_reader':len(native),
             'base_checkpoint_registry_sha256':base.CHECKPOINT_REGISTRY_PIN,'physical_geometry':receipt['physical_geometry'],
             'blind_wire_sha256':receipt['blind_wire_sha256'],'letter_token_ids':receipt['letter_token_ids'],
             'validation_key_accessed':False,'raw_rows_exported_here':False,'readers':reports}
    return prior,exact,chars,tokens,summary


def options(parser):
    for name in ('piqa','piqa-audit','e314','e334','results','inference'):
        parser.add_argument('--'+name,type=Path,required=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    options(p)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        print(seal(a.output,enc(qualify(a)[-1])))
    except (SourceStop,ValueError,OSError,TypeError,KeyError,RuntimeError):
        raise SystemExit('Social IQa reader qualification stopped. The answer key remained sealed.') from None
