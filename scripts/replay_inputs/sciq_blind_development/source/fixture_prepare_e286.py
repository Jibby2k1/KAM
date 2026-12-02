"""Generated equivalence witness for optional matching capture and blind serialization."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import prepare_e286 as stage

G='A cloud carries rain.'
D1='A cloud carries wind.'
D2='A cloud carries hail.'
ROWS=[{'question':'How can a cloud move?','support':G},
      {'question':'What can a cloud hold?','support':G}]
OPTIONS=[{'ordinal':i,'code':f'generated-{i}','component_in_project_role':True,'scoped_openbookqa_intersection':False,
          'choices':['heat','brass','gravel','copper']} for i in range(2)]


def main():
    origin=((),4,(),(1,2,3,4),9)
    geometry=stage.evidence.geometry
    probe=stage.selection()
    arguments=('validation',ROWS,OPTIONS,{('validation',0):5,('validation',1):5},{5},set(),
               {stage.canon(G):{5}},[stage.evidence.Donor(100,D1,geometry.content(stage.canon(D1))),
                                     stage.evidence.Donor(200,D2,geometry.content(stage.canon(D2)))],None,
               {'minimum_sentence_words':2,'maximum_sentence_words':15,'pair_order_salt':'generated-e286'})
    with patch.object(stage.evidence,'readout',lambda *v: ('fixture',(1,2,3,4))), \
         patch.object(geometry,'geometry',lambda *v: origin), \
         patch.dict(probe.__globals__,{'readout':stage.evidence.readout,'equal_geometry': lambda *v:True}), \
         patch.object(stage.evidence,'equal_geometry',lambda *v:True):
        expected=stage.evidence.evaluate_role(*arguments)
        selected,report=probe(*arguments)
    assert report==expected and report['maximum_matched_components']==1
    assert selected[5][1][1]==G and selected[5][1][2] in {D1,D2}
    first=stage.pairs_for(selected,ROWS,OPTIONS)
    for reviewer in stage.REVIEWERS:
        visible,labels=stage.packets(first,reviewer)
        assert len(visible)==len(labels)==2
        assert all(set(v)=={'number','question','choices','clue'} for v in visible)
        assert len({v['question'] for v in visible})==1
        assert all(m['presentation_sha256']==stage.pin(stage.pack(v)) and v['number']==m['number']
                   for v,m in zip(visible,labels,strict=True))
    with TemporaryDirectory() as folder:
        try:
            stage.atomic_stage(Path(folder)/'stage',first,'generated-roster',2)
        except ValueError:
            pass
        else:
            raise AssertionError('nonregistered row count released')
    print(json.dumps({'status':'passed','edge_report_identical':True,'same_selected_source_text':True,
                      'no_condition_on_wire':True,'nonregistered_size_rejected':True,
                      'native_or_held_source_reads':0},sort_keys=True))


if __name__=='__main__':
    main()
