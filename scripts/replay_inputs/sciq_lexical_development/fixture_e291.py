"""Fixed synthetic cases for the SciQ lexical and aggregate arithmetic."""

import json

import prepare_e291 as study
import grade_e291 as scorer


def cell(code,group,question,source,options):
    mentions,predictions=study.features(question,source,options)
    return {'code':code,'group':group,'covered':bool(study.canon(source)),'support_present':bool(study.canon(source)),
            'mentions':mentions,'predictions':predictions}


def main():
    first=cell('one','shared','How does running water change rock?',
               'A moving stream can cause ROCK\n EROSION. Rock erosion is familiar.',
               ['rock erosion','soil collapse','cloud drift','an empty trough'])
    assert first['mentions']==['A']
    assert first['predictions']['question_overlap']['choice']=='A'

    second=cell('two','shared','Can a rock change over time?',
                'The glowing type and a clear gem were shown.',
                ['the glowing type','a clear gem','a sandstone sample','one example'])
    assert second['mentions']==['A','B']
    assert second['predictions']['support_literal_unique']['choice'] is None
    assert second['predictions']['question_overlap']['top_tie_size']==4

    third=cell('three','own','Which one is taller?','  \r\n',['?','the x','the y','the z'])
    assert third['mentions']==[] and third['predictions']['support_term_overlap']['top_tie_size']==4

    fourth=cell('four','own2','What do we call stones?',' a repeated stone looks unchanged.',
                ['repeated stone','Repeated   Stone','water stream','stony sample'])
    assert fourth['mentions']==['A','B']
    assert fourth['predictions']['support_term_overlap']['top_tie_size']==2

    fifth=cell('five','own3','Which material has metal lead?', 'The mineral has native gold.',
               ['native gold','metal lead','compound zinc','the light dust'])
    assert fifth['mentions']==['A']
    assert fifth['predictions']['question_jaccard']['choice']=='B'
    for item in (first,second,third,fourth,fifth):
        scorer.require_prediction(item)
    try:
        scorer.require_prediction({**fourth,'mentions':['A','A']})
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate mention slot was not rejected')

    truth={'one':'A','two':'C','three':'D','four':'B','five':'B'}
    result=scorer.grade_panel([first,second,third,fourth,fifth],truth,29,256)
    literal=result['methods']['support_literal_unique']
    assert result['components']==4 and result['rows']==5
    assert literal['correct']==1 and literal['answered']==2
    assert literal['coverage']==.4 and literal['complete_accuracy']==.2 and literal['conditional_accuracy']==.5
    assert result['literal_slot_multiplicity']['2']['rows']==2
    assert result['literal_slot_multiplicity']['2']['official_choice_mentioned']==1
    assert literal['no_literal_match']==1 and literal['multiple_literal_matches']==2
    blank=scorer.grade_panel([second,third],truth,39,64)['methods']['support_literal_unique']
    assert blank['conditional_accuracy'] is None and blank['percentile_95']['conditional_accuracy']['undefined_draws']==64
    assert first['mentions']==['A'] and second['mentions']==['A','B']
    assert scorer.percentile95([1,1,1])==[1,1]
    assert scorer.percentile95([0,1])==[.025,.975]
    print(json.dumps({'status':'generated_lexical_and_cluster_arithmetic_passed','native_rows_or_label_reads':0,
                      'normalized_multi_slot_abstains':True,'repeated_same_slot_hits_once':True,
                      'ties_abstain':True,'empty_signal_ties':True,'conditional_denominator_undefined_checked':True,
                      'component_rows_retained_together':result['components']==4},sort_keys=True))


if __name__=='__main__':
    main()
