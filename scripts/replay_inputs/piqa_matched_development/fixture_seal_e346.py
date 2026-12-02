"""Independently reject incomplete, altered or misaligned PIQA output before any label use."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import score_e346 as grader
from common_e346 import STUDY, encode
from read_e346 import CHECKS
from seal_e346 import ADAPTER_HASH, digest, read_doc, seal, typed_float, wash_admission, wash_predictions


class AdmissionTest(TestCase):
    def setUp(self):
        self.binding = {'study':STUDY,'protocol_sha256':'a','source_receipt_sha256':'b',
                        'reader_receipt_sha256':'c','slot':0,'model_key':'fixture'}
        self.geometry = [('full',64,2),('letter-native',64,1)]
        self.memory = {'peak_allocated_bytes':16,'peak_reserved_bytes':20}
        self.adm = {**self.binding, 'setup_s':3.,'passed':True,'projected_s':3.+1.30*(.2*3+.4*2)+60.,
                    'native_wire_opened_before_admission':False,'memory':self.memory,
                    'cells':[{'mode':mode,'width':w,'batches':n,'generated_checks':dict.fromkeys(CHECKS,True),
                              'reference_max_delta':.125,'seconds':[dt/2,dt]}
                             for (mode,w,n),dt in zip(self.geometry,(.2,.4),strict=True)]}

    def test_replay_and_refuse_changed_admission(self):
        wash_admission(self.adm,self.binding,self.geometry)
        cases = [(('passed',),False),(('native_wire_opened_before_admission',),True),
                 (('projected_s',),81.),(('cells',1,'mode'),'letter-mirror'),
                 (('cells',1,'seconds'),[.3,False]),(('cells',0,'reference_max_delta'),.126),
                 (('cells',0,'generated_checks',CHECKS[0]),1),(('memory','peak_allocated_bytes'),21)]
        for keys, alteration in cases:
            item = deepcopy(self.adm)
            cursor = item
            for key in keys[:-1]:
                cursor = cursor[key]
            cursor[keys[-1]] = alteration
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                wash_admission(item,self.binding,self.geometry)

    def test_score_bytes_and_causal_span_are_both_bound(self):
        reg, adm = 'registry','admission'
        expected = {'adapter_sha256':'adapter','model_fingerprints':'actual bytes'}
        receipt = {'blind_wire_sha256':'wire','letter_token_ids':[362,426]}
        native = {**self.binding,'status':'complete','admission_sha256':adm,'source_wire_sha256':'wire',
                  'letter_token_ids':[362,426],'base_checkpoint_registry_sha256':reg,'adapter_sha256':'adapter',
                  ADAPTER_HASH:digest(b'actual bytes'),'memory':self.memory,'application_s':5.,
                  'width_timing':[{'mode':mode,'width':width,'seconds':[.25]*n,'first_native_batch_repeat_exact':True}
                                  for mode,width,n in self.geometry],
                  'rows':[{'ordinal':0,'mode':'full','solution':0,'chars':7,'target_tokens':2,'logprob_sum':-1.25},
                          {'ordinal':0,'mode':'letter-native','solution':-1,'logits':[1.,-2.25]}]}
        keys = [(0,'full',0),(0,'letter-native',-1)]
        extents = [(7,2),(None,None)]
        with patch('seal_e346.coordinates',return_value=keys):
            self.assertEqual(wash_predictions(native,self.binding,receipt,adm,reg,expected,self.geometry,extents),.75)
            for field, value in (('target_tokens',3),('chars',8),('logprob_sum',.125),('ordinal',False)):
                bad = deepcopy(native)
                bad['rows'][0][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    wash_predictions(bad,self.binding,receipt,adm,reg,expected,self.geometry,extents)
            bad = deepcopy(native)
            bad['rows'][1]['logits'][0] = .1
            with self.assertRaises(ValueError):
                wash_predictions(bad,self.binding,receipt,adm,reg,expected,self.geometry,extents)

    def test_floats_and_exact_private_file(self):
        for x in (float('nan'),False,.1,3.5e38):
            self.assertFalse(typed_float(x))
        self.assertTrue(typed_float(-0.01171875,bf16=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.json'
            commitment = seal(path,encode({'x':1}))
            self.assertEqual(read_doc(path,100,commitment),({'x':1},commitment))
            with self.assertRaises(ValueError):
                read_doc(path,100,'x'*64)
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                read_doc(path,100,commitment)

    def test_incomplete_readers_or_modified_source_stop_before_request(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp)/"never-create",source=Path(tmp))
            for missing in ('replay_seven','replay_source'):
                with patch.object(grader,'replay_seven'), patch.object(grader,'replay_source'), \
                     patch.object(grader,missing,side_effect=ValueError('generated stop')), \
                     patch.object(grader,'one_label_request') as request:
                    with self.assertRaises(ValueError):
                        grader.obtain_key(args)
                    request.assert_not_called()
                    self.assertFalse(args.output.exists())

    def test_exact_binary_source_key_lines(self):
        self.assertEqual(grader.label_lines(b'0\n1\n1\n0\n',4),[0,1,1,0])
        for raw in (b'0\n0',b'1\r\n',b'2\n',b' 0\n',b'0\n\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                grader.label_lines(raw,1)


if __name__ == '__main__':
    main(verbosity=2)
