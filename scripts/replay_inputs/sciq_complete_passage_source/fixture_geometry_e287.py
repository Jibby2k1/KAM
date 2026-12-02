"""Whole-field geometry and no-passage prompt canaries with exact tokenizer."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import prepare_e287 as stage


SOURCES=('A cloud carries water. Air can cool.\nThen water condenses.',
         'A cloud carries rain. Air can cool.\nThen water condenses.',
         'One lens bends light.\n\nThis changes the apparent direction.',
         'Les nuages transportent de l’eau.\r\nLa matière circule.',
         'A change is measured over time.\tThis measurement uses a meter.')
ADDITIONS=('',' Extra facts may follow.','\n','  \r\n','\tTwice.','\u2009',' ∆ units?',' 你好。')
PROMPTS=('Which feature appears in the example?','What forms when clouds cool?')
CHOICES=('steam rising','surface metal','flowing water','an open flame')


class Count:
    def __init__(self,tok):
        self.tok=tok
        self.calls=0

    def encode(self,*args,**kwargs):
        self.calls+=1
        return self.tok.encode(*args,**kwargs)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',required=True,type=Path)
    args=parser.parse_args()
    from tokenizers import Tokenizer
    spec=stage.lock()['evidence']
    stage.checked(args.tokenizer,spec['llama_tokenizer_sha256'],32<<20)
    tok=Tokenizer.from_file(str(args.tokenizer))
    direct,quick=Count(tok),Count(tok)
    hits=seen=0
    for source,stem in product(SOURCES,PROMPTS):
        no_passage,labels=stage.evidence.readout(tok,stem,CHOICES)
        assert no_passage.startswith('Question: ') and '\nAnswer:' in no_passage and 'Fact:' not in no_passage
        target=stage.geometry(tok,source,no_passage,stage.LETTERS)
        assert target is not None and target[3]==labels
        for candidate,extra in product(SOURCES,ADDITIONS):
            donor=candidate+extra
            ref=stage.geometry(direct,donor,no_passage,stage.LETTERS)==target
            alt=stage.equal_geometry(quick,donor,no_passage,stage.LETTERS,target)
            assert ref==alt
            seen+=1
            hits+=ref
    stem=PROMPTS[0]
    prompt,labels=stage.evidence.readout(tok,stem,CHOICES)
    target=stage.geometry(tok,SOURCES[0],prompt,stage.LETTERS)
    stale=(*target[:3],(*labels[:-1],labels[-1]+1),target[4])
    assert not stage.equal_geometry(tok,SOURCES[0],prompt,stage.LETTERS,stale)
    assert stage.phrase_present(stage.canon('We saw flowing\n water in a river.'),'flowing water')
    assert not stage.phrase_present(stage.canon('The water was flowing.'),'flowing water')
    assert stage.old_identity('donor-component',1)!=stage.old_identity('validation-component',1)
    print(json.dumps({'status':'whole_field_exact_parity','comparisons':seen,'accepted':hits,
                      'direct_encodes':direct.calls,'precheck_encodes':quick.calls,
                      'native_rows_or_truth_opened':0,'same_question_and_letter_interface_no_passage':True,
                      'complete_choice_echo_excluded_across_linebreak':True,'changed_label_append_rejected':True},sort_keys=True))


if __name__=='__main__':
    main()
