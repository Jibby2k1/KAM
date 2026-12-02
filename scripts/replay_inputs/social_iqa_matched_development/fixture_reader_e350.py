"""Generated three-way projection, layout and packed-read checks."""
from importlib import import_module
from pathlib import Path
from re import findall, S
from unittest import TestCase, main
import sys

import torch

from common_e350 import CONT, MODES, ORDERS, batches, census, coordinates
from read_e350 import piqa_mode, reader_class
from render_e350 import render, suffixes


def fixture_tokens(text):
    special={' A':601,' B':602,' C':603}
    return [special[s] if s in special else ord(s) for s in findall(r' [ABC]$|.',text,S)]


class ThreeWayControls(TestCase):
    @classmethod
    def setUpClass(cls):
        home=Path(__file__).resolve().parents[1]/'piqa_matched_development_e346'
        sys.path.insert(0,str(home))
        cls.parent=import_module('read_e346')
        older=import_module('fixture_reader_e346')
        three=reader_class(cls.parent)
        class LocalThree(three,older.GeneratedReader):
            letters=torch.tensor([1,2,3])
        cls.reader=LocalThree()

    def test_layouts_and_original_candidate_denominator(self):
        item={'ordinal':0,'context':'Someone wrote something.','question':'What did they write?',
              'options':['option zero','option one','third option']}
        options=item['options']
        entries=list(suffixes(item,fixture_tokens))
        self.assertEqual([(0,row[0],row[1]) for row in entries],coordinates(1))
        for mode,idx,_,_start,chars,text,letters in entries:
            if mode in CONT:
                self.assertEqual(chars,len(options[idx]))
                self.assertEqual(text.endswith('\nA: '+options[idx]),True)
                self.assertEqual(item['context'] in text,mode=='full')
                self.assertIsNone(letters)
            else:
                self.assertEqual(letters,[601,602,603])
                for slot,which in zip('ABC',ORDERS[mode],strict=True):
                    self.assertIn(f'{slot}. {options[which]}',text)
        document,le,sha=render([item],fixture_tokens)
        self.assertEqual(len(document),12)
        self.assertEqual(le,[601,602,603])
        self.assertEqual(len(sha),64)

    def test_three_way_score_and_numerical_guard(self):
        for mode in MODES:
            rows=self.parent.generated_batch(piqa_mode(mode),64,11,(1,2))
            checks,delta=self.reader.generated_checks(rows,64,mode,(1,2))
            self.assertEqual(checks,dict.fromkeys(self.parent.CHECKS,True))
            self.assertEqual(delta,0)
            vals=self.reader.scores(rows,64,mode)
            if mode not in CONT:
                self.assertTrue(all(len(v)==3 for v in vals))
            self.assertTrue(self.reader.check_scores(vals,mode))
        self.assertFalse(self.reader.check_scores(tuple(torch.zeros(2) for _ in range(8)),'letter-012'))

    def test_native_schedule_cardinality_and_filler(self):
        rows=[{'ordinal':i,'mode':mode,'solution':s,'tokens':[1]*(8+i),
               'prefix':5 if mode in CONT else None} for i,mode,s in coordinates(17)]
        c=census(rows)
        self.assertEqual(sum(x['rows'] for x in c),204)
        self.assertEqual(sum(x['batches'] for x in c),32)
        responses=[]
        for mode,width,real,physical in batches(rows):
            self.assertEqual(width,64)
            self.assertEqual(physical,real+[real[0]]*(8-len(real)))
            responses.extend((r['ordinal'],mode,r['solution']) for r in real)
        self.assertEqual(sorted(responses),sorted(coordinates(17)))


if __name__=='__main__':
    torch.set_num_threads(1)
    main(verbosity=2)
