"""Offline mock HTTP wiring plus real frozen parser against a generated ZIP."""
from hashlib import sha256
from http.client import HTTPSConnection, HTTPResponse
from io import BytesIO
import json
import os
from pathlib import Path
from stat import S_IMODE
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
from zipfile import ZIP_STORED, ZipFile

import run_diagnostic_e317 as launch


class FakeSocket:
    """The real stdlib HTTP parser reads exact canned bytes, with no network."""
    def __init__(self,wire):
        self.wire=wire

    def makefile(self,*args,**kwargs):
        return BytesIO(self.wire)


class Wire:
    def __init__(self,status=200,headers=(),payload=None,raises=None):
        body=b'0'*launch.EXACT_BYTES if payload is None else payload
        expected=f'Content-Length: {len(body)}\r\n' if not headers else ''.join(f'{k}: {v}\r\n' for k,v in headers)
        self.wire=f'HTTP/1.1 {status} Offline-test\r\n{expected}\r\n'.encode()+body
        self.raises=raises
        self.invocations=[]
        self.calls=[]
        self.closes=0

    def connect(self,host,port,seconds):
        self.invocations.append((host,port,seconds))
        return self

    def request(self,method,path,*,headers):
        self.calls.append((method,path,headers))
        if self.raises:
            raise self.raises

    def getresponse(self):
        response=HTTPResponse(FakeSocket(self.wire),method='GET')
        response.begin()
        return response

    def close(self):
        self.closes+=1


def generated_zip(*,invalid=False):
    design=json.loads((launch.RECOVERY/'v1-reference/SOURCE_DESIGN_E317.json').read_bytes())['frame']
    header=design['required_header_in_order']
    index={name:k for k,name in enumerate(header)}
    entries=[]
    for k in range(21):
        fields=['1'*57000]+['0']*(len(header)-1)
        fields[index['USPS']]='ZZ'
        fields[index['GEOID']]=str(9100000+k)
        fields[index['NAME']]='Generated place '+str(k)
        fields[index['LSAD']]='25' if not invalid or k else '7'
        fields[index['ALAND']]='1'*57000
        entries.append(fields)
    out=BytesIO()
    def encode_payload():
        out.seek(0)
        out.truncate(0)
        lines=['\t'.join(header),*['\t'.join(row) for row in entries]]
        with ZipFile(out,'w',compression=ZIP_STORED) as z:
            z.writestr(design['expected_zip_member'],'\n'.join(lines)+'\n')
        return out.getvalue()
    raw=encode_payload()
    padding=launch.EXACT_BYTES-len(raw)
    assert 0<=padding<65000
    entries[-1][index['ALAND']]+='1'*padding
    result=encode_payload()
    assert len(result)==launch.EXACT_BYTES
    return result


class Cases(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory=Path(self.temp.name)/'one'
        self.parser_calls=[]

    def execute(self,mock,diag=None):
        def no_calls(path):
            self.parser_calls.append(path)
            raise AssertionError('transport failure reached parser')
        result=launch.run(self.directory,preflight_check=lambda:None,connect=mock.connect,diagnostic=diag or no_calls)
        parts=urlsplit(launch.URL)
        self.assertEqual(mock.invocations,[(parts.hostname,443,launch.TIMEOUT)])
        self.assertEqual(mock.calls,[('GET',parts.path,{**launch.APP_HEADERS,'Connection':'close'})])
        self.assertEqual(mock.closes,1)
        return result

    def stop(self,mock,code,observed=0):
        digest=self.execute(mock)
        path=self.directory/'transport-stop.safe.json'
        safe=json.loads(path.read_bytes())
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),digest)
        self.assertEqual(safe['stop_code'],code)
        self.assertEqual(safe['observed_body_bytes'],observed)
        self.assertEqual(safe['new_get_attempts'],1)
        self.assertEqual(safe['new_head_attempts'],0)
        self.assertEqual(safe['new_wikidata_attempts'],0)
        self.assertIs(safe['roster_admitted'],False)
        self.assertIs(safe['followup_authorized'],False)
        self.assertIs(safe['body_retained_owner_only'],False)
        self.assertIsNone(safe['wire_sha256'])
        self.assertEqual(list((self.directory/'owner-only').iterdir()),[])
        self.assertFalse(self.parser_calls)
        return safe

    def successful_response(self,invalid=False):
        payload=generated_zip(invalid=invalid)
        digest=sha256(payload).hexdigest()
        mock=Wire(payload=payload,headers=[('Content-Length',str(launch.EXACT_BYTES)),('Content-Encoding','identity')])
        def diagnose(path):
            self.parser_calls.append(path)
            proof=self.directory/'transport-receipt.safe.json'
            wire=json.loads(proof.read_bytes())
            self.assertEqual(wire['wire_sha256'],digest)
            self.assertEqual(wire['status'],'transport_sealed')
            self.assertEqual(wire['observed_body_bytes'],launch.EXACT_BYTES)
            self.assertFalse(wire['immutable_parser_called_before_transport_seal'])
            self.assertEqual(S_IMODE(path.stat().st_mode),0o600)
            self.assertEqual(S_IMODE(path.parent.stat().st_mode),0o700)
            self.assertEqual(S_IMODE(proof.stat().st_mode),0o600)
            self.assertEqual(launch.file_hash(path),digest)
            return launch.offline_diagnostic(path)
        safe_hash=self.execute(mock,diagnose)
        path=self.directory/'diagnostic.safe.json'
        record=json.loads(path.read_bytes())
        self.assertEqual(record['status'],'row_predicate_stop' if invalid else 'diagnostic_parsers_agree')
        self.assertEqual(record['fatal_rows'],1 if invalid else 0)
        self.assertEqual(record['physical_data_rows'],21)
        self.assertEqual(len(self.parser_calls),1)
        self.assertEqual(launch.file_hash(path),safe_hash)
        self.assertFalse(record['roster_admitted'])
        self.assertFalse(record['followup_authorized'])
        with self.assertRaises(FileExistsError):
            launch.run(self.directory,preflight_check=lambda:None,connect=mock.connect,diagnostic=diagnose)
        self.assertEqual(len(mock.calls),1)
        self.assertEqual(len(list((self.directory/'owner-only').iterdir())),1)

    def test_full_body_real_immutable_parser(self):
        self.successful_response()

    def test_source_row_predicate_stop_after_body_seal(self):
        self.successful_response(invalid=True)

    def test_redirect(self):
        r=self.stop(Wire(status=302,headers=[('Location','https://example.org/')]),'unexpected_http_status_or_redirect')
        self.assertEqual(r['http_status'],302)
        self.assertNotIn('example.org',json.dumps(r))

    def test_denied(self):
        self.assertEqual(self.stop(Wire(status=403),'unexpected_http_status_or_redirect')['http_status'],403)

    def test_partial_status(self):
        self.stop(Wire(status=206),'unexpected_http_status_or_redirect')

    def test_range_header(self):
        self.stop(Wire(headers=[('Content-Length',str(launch.EXACT_BYTES)),('Content-Range','bytes 0-10/20')]),'partial_content_header')

    def test_unsupported_encoding(self):
        self.stop(Wire(headers=[('Content-Length',str(launch.EXACT_BYTES)),('Content-Encoding','gzip')]),'unsupported_wire_encoding')

    def test_duplicate_encoding(self):
        self.stop(Wire(headers=[('Content-Encoding','identity'),('Content-Encoding','identity')]),'unsupported_wire_encoding')

    def test_transfer_coding(self):
        self.stop(Wire(headers=[('Content-Length',str(launch.EXACT_BYTES)),('Transfer-Encoding','chunked')]),'unsupported_transfer_framing')

    def test_missing_length(self):
        self.stop(Wire(headers=[('X-Offline-Test','present')]),'missing_ambiguous_or_invalid_content_length')

    def test_duplicate_length(self):
        expected=str(launch.EXACT_BYTES)
        self.stop(Wire(headers=[('Content-Length',expected),('Content-Length',expected)]),'missing_ambiguous_or_invalid_content_length')

    def test_bad_length(self):
        self.stop(Wire(headers=[('Content-Length','prefix')]),'missing_ambiguous_or_invalid_content_length')

    def test_inexact_length(self):
        self.stop(Wire(headers=[('Content-Length',str(launch.EXACT_BYTES+1))]),'declared_representation_length_differs')

    def test_truncated_body(self):
        self.stop(Wire(headers=[('Content-Length',str(launch.EXACT_BYTES))],payload=b'0'*(launch.EXACT_BYTES-1)),
                  'truncated_representation',launch.EXACT_BYTES-1)

    def test_raw_body_overrun_and_partial_file_cleanup(self):
        # HTTPResponse.read would hide this extra byte after Content-Length.
        self.stop(Wire(headers=[('Content-Length',str(launch.EXACT_BYTES))],payload=b'0'*(launch.EXACT_BYTES+9999)),
                  'body_overrun_beyond_declared_representation',launch.EXACT_BYTES+1)

    def test_timeout(self):
        self.stop(Wire(raises=TimeoutError('offline test never allowed to leak raw exception')),'single_request_timeout')

    def test_transport_failure(self):
        self.stop(Wire(raises=OSError('offline failure detail')),'single_transport_unavailable')

    def test_unsealed_prior_inputs_stop_before_transport(self):
        mock=Wire()
        def modified():
            raise launch.Stop('immutable_artifact_pin_differs')
        launch.run(self.directory,preflight_check=modified,connect=mock.connect,diagnostic=lambda _:None)
        row=json.loads((self.directory/'transport-stop.safe.json').read_bytes())
        self.assertEqual(row['new_get_attempts'],0)
        self.assertEqual(mock.calls,[])
        self.assertIs(row['roster_admitted'],False)

    def test_decline_raw_unexpected_parser_output_and_keep_wire(self):
        mock=Wire()
        def leak(path):
            self.parser_calls.append(path)
            return 0,b'{"name":"synthetic"}'
        self.execute(mock,leak)
        row=json.loads((self.directory/'diagnostic-stop.safe.json').read_bytes())
        self.assertEqual(row['stop_code'],'offline_diagnostic_authority_or_status_differs')
        self.assertNotIn('synthetic',json.dumps(row))
        self.assertEqual(len(list((self.directory/'owner-only').iterdir())),1)
        self.assertFalse(row['followup_authorized'])

    def test_stdlib_serialized_request_with_ambient_proxy_metadata(self):
        sent=[]
        peers=[]
        mock=Wire(status=403,headers=[('Content-Length','0')],payload=b'')
        class RoutedWire(FakeSocket):
            def sendall(self,wire):
                sent.append(bytes(wire))
            def close(self):
                pass

        def connect_to_generated_socket(connection):
            peers.append((connection.host,connection.port,connection.timeout,
                          connection._context.check_hostname,connection._context.verify_mode,connection._tunnel_host))
            connection.sock=RoutedWire(mock.wire)

        with patch.object(HTTPSConnection,'connect',connect_to_generated_socket), patch.dict(os.environ,{
                'HTTPS_PROXY':'http://example.invalid:1','HTTP_PROXY':'http://example.invalid:1',
                'ALL_PROXY':'http://example.invalid:1','NO_PROXY':''}):
            launch.run(self.directory,preflight_check=lambda:None,connect=launch.direct_connection)
        self.assertEqual(peers,[('www2.census.gov',443,12,True,launch.ssl.CERT_REQUIRED,None)])
        request=b''.join(sent).decode('ascii')
        rows=request.split('\r\n')
        self.assertEqual(rows[0],'GET '+urlsplit(launch.URL).path+' HTTP/1.1')
        fields=dict(row.split(': ',1) for row in rows[1:] if row)
        self.assertEqual(fields,{'Host':'www2.census.gov',**launch.APP_HEADERS,'Connection':'close'})
        result=json.loads((self.directory/'transport-stop.safe.json').read_bytes())
        self.assertEqual(result['new_get_attempts'],1)
        self.assertEqual(result['http_status'],403)
        self.assertEqual(result['observed_body_bytes'],0)

    def test_original_contract_pins_replay(self):
        launch.preflight()
        self.assertFalse(launch.OUTPUT.exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
