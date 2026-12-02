from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock

import source_e346 as study


def row(goal, a, b):
    return {'goal': goal, 'sol1': a, 'sol2': b}


class PiqaSourceFixture(TestCase):
    def test_complete_matching_schema_and_connected_identity(self):
        examples = [
            row('Green shelf', 'Blue paint', 'Red paint'),
            row('ＧREEN shelf', 'A tall book', 'A small book'),
            row('Test question', 'Red paint', 'BLUE paint'),
            row('A bicycle', 'Wheel.', 'Wheel!'),
            row('A window', 'Spray', 'Rag'),
        ]
        raw = b''.join(study.encode(x) for x in examples)
        parsed = study.panel(raw, 5)
        self.assertEqual([x['ordinal'] for x in parsed], list(range(5)))
        self.assertEqual(study.group_members(parsed), [[0, 1, 2], [3], [4]])

    def test_malformed_and_outside_projection(self):
        valid = study.encode(row('Guide', 'A ladder', 'A mat'))
        for raw in (valid[:-1], b'\xff\n', b'{"goal":"x","goal":"y","sol1":"a","sol2":"b"}\n',
                    b'{"goal":"x","sol1":"a","sol2":"b","label":0}\n',
                    study.encode(row('Guide', 'A ladder', 'A ladder')),
                    study.encode(row('Guide', '  ', 'Effort')), valid + valid):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                study.panel(raw, 1)

    def test_exact_publisher_initial_metadata_then_stops(self):
        cfg = study.lock()
        reply = Mock(status=302, headers=Message())
        reply.headers['Location'] = 'https://unit.example/test'
        session = Mock()
        session.getresponse.return_value = reply
        with TemporaryDirectory() as scratch:
            output = Path(scratch) / 'scope'
            pin, status = study.run(output, factory=lambda hostname: session)
            self.assertEqual(status, 'author_validation_prompt_source_stopped')
            self.assertEqual(len(pin), 64)
            self.assertEqual([p.name for p in output.iterdir()], ['source.safe.json'])
        self.assertEqual(session.request.call_count, 1)
        method, route = session.request.call_args.args
        self.assertEqual(method, 'GET')
        self.assertIn(cfg['revision'], route)
        self.assertTrue(route.endswith('piqa/data/valid.jsonl'))
        reply.read.assert_not_called()

    def test_git_blob_digest_matches_standard_header(self):
        self.assertEqual(study.git_object_digest(b''), 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391')
        self.assertEqual(study.git_object_digest(b'hello\n'), 'ce013625030ba8dba906f756967f9e9ca394464a')


if __name__ == '__main__':
    main()
