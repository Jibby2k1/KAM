"""Generated component and complete-support matching gate canary."""

from argparse import ArgumentParser
import json
from pathlib import Path

import prepare_e287 as study


def suite(tok):
    source='A cloud carries rain. Air can cool.\nThen rain falls.'
    same='A cloud carries hail. Air can cool.\nThen hail falls.'
    ordinary='A cloud holds hot gravel. Air can cool.\nThen rain falls.'
    dormant='A cloud carries dust. Air can cool.\nThen dust falls.'
    echo='Hot\n gravel harms some plants.'
    question='What can a cloud carry?'
    opts=['hot gravel','an iron cube','a clear gem','bright coal']
    rows=[{'question':question,'support':source},{'question':question,'support':dormant},
          {'question':question,'support':echo}]
    group={('validation',0):101,('validation',1):102,('validation',2):103}
    blind=[{'ordinal':i,'component_in_project_role':True,'scoped_openbookqa_intersection':False,
            'choices':opts} for i in range(3)]
    donors=[study.Passage(i,text,study.canon(text),study.content(study.canon(text)),study.pin(text.encode()))
            for i,text in ((201,same),(202,ordinary))]
    prev={study.old_identity('validation-component',102)}
    selected,report=study.match(rows,blind,group,{101,102,103},set(),prev,set(),donors,tok)
    assert selected=={101:(201,(0,source,same))}
    assert report['screen_counts']=={'row_has_candidate':1,'previous_target_component_rows':1,
                                     'complete_choice_in_source_rows':1}
    assert report['candidate_graph_counts']=={'question_matched_candidate_edges':2,'fully_matched_candidate_edges':1}
    return {'status':'whole_passage_link_canary_complete','generated_rows':3,'matched':len(selected),
            'native_labels_read':0,'reserved_target_excluded':True,'cross_line_literal_echo_excluded':True,
            'observed_support_fields_exact':True}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',type=Path,required=True)
    args=p.parse_args()
    from tokenizers import Tokenizer
    spec=study.lock()['evidence']
    study.checked(args.tokenizer,spec['llama_tokenizer_sha256'],32<<20)
    print(json.dumps(suite(Tokenizer.from_file(str(args.tokenizer))),sort_keys=True))


if __name__=='__main__':
    main()
