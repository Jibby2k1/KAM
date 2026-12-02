"""Exercise Social IQa key discipline and app score shape without any native archive."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch
from zipfile import ZipFile

import score_e350
from score_e350 import binary_labels, open_key
from source_boundary import KEY, PROMPTS, ROOT, Release, SourceStop, digest, directory, key_commitment


class SealChecks(TestCase):
    def test_exact_valid_labels_only(self):
        self.assertEqual(binary_labels(b'1\n3\n2\n',3),[0,2,1])
        for rejected in (b'0\n2\n3\n',b'1\n 2\n3',b'1\n2\n3\n4\n',b'1\n\n3\n'):
            with self.subTest(rejected=rejected), self.assertRaises(SourceStop):
                binary_labels(rejected,3)

    def test_only_exact_key_member_opened_at_this_phase(self):
        stage=BytesIO()
        with ZipFile(stage,'w') as z:
            z.writestr(PROMPTS,b'prompt bytes not opened')
            z.writestr(KEY,b'1\n2\n3\n')
            z.writestr(ROOT+'/train.jsonl',b'train member never opened')
        wire=stage.getvalue()
        release=Release(len(wire),digest(wire),3)
        with ZipFile(BytesIO(wire)) as z:
            signed=key_commitment(directory(z)[1],release)
        opened=[]
        original=ZipFile.open
        def observe(z,member,*args,**kwargs):
            opened.append(member.filename)
            return original(z,member,*args,**kwargs)
        with patch.object(ZipFile,'open',observe):
            self.assertEqual(open_key(wire,signed,release)[0],[0,1,2])
            self.assertEqual(opened,[KEY])
            with self.assertRaises(SourceStop):
                open_key(wire,'0'*64,release)
            self.assertEqual(opened,[KEY])

    def test_missing_reader_terminal_stops_before_decoding_gold(self):
        with TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp)/'never-creates')
            with patch.object(score_e350,'qualify',side_effect=SourceStop('no blind terminal')), \
                 patch.object(score_e350,'lock'),patch.object(score_e350,'open_key') as key_decode:
                with self.assertRaises(SourceStop):
                    score_e350.score(args,decoder=key_decode)
                key_decode.assert_not_called()
                self.assertFalse(args.output.exists())


if __name__=='__main__':
    main(verbosity=2)
