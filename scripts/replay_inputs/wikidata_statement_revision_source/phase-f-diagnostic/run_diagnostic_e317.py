"""One directly authorized Census GET, then the exact existing offline diagnostic."""
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import re
import signal
import ssl
from stat import S_IMODE
import subprocess
import sys
from time import monotonic
from urllib.parse import urlsplit


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RECOVERY=ROOT/'phase-f-recovery-v2'
OUTPUT=HERE/'owner-run'
CONTRACT_PIN='6c9cb0c7c2331f2fae7d886e367fa452f859e58e55877e232e48b1811e303133'
RECOVERY_MANIFEST_PIN='f840b937a8f385e58e519932ef929c2941e89c8e04ddd7e41a9f60afbf448741'
RECOVERY_ARCHIVE_PIN='3d38890f73866405b4d9fa315df7b9a095113f82153e7697bca632df0d7516bd'
RECOVERY_PARSER_PIN='0de71e4200d74b9fb0c0b6f3778faac15642fa964bc0bcbe56767ea1f6f5f766'
V1_ARCHIVE_PIN='3405682e547f7f6e046c6e1dbfbc3075b09a8e173d85f31f4f583df579e6e038'
V1_STOP_PIN='447341e24639a1a72b539cf0d71c266461ba51a84f944b06eb06a1f8ce09216e'
URL='https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_place_national.zip'
EXACT_BYTES=1206088
FILE_LIMIT=2097152
ORIGINAL_TOTAL_LIMIT=4194304
MEMBER_LIMIT=8388608
READ_BLOCK=65536
TIMEOUT=12
APP_HEADERS={'Accept':'application/zip, application/octet-stream','Accept-Encoding':'identity',
             'User-Agent':'KAMRevisionResearchBot/1.0 (+https://github.com/Jibby2k1/KAM)'}
BASE_SCHEMA={'canonical_telemetry_version','kind','roster_admitted','native_requests_performed_by_this_program',
             'zip_encoded_bytes','zip_sha256','member_decoded_bytes','member_sha256','independent_parsers_agree','status'}
COUNT_SCHEMA={'physical_data_rows','fully_projectable_rows','fatal_rows','predicate_counts_nonexclusive',
              'structurally_wide_row_type_counts','geography_rows_emitted','invalid_row_values_emitted'}
PREDICATES=(
    'field_count_not_12',
    'usps_not_two_uppercase_ascii_letters',
    'geoid_not_seven_ascii_digits',
    'geoid_is_two_digit_state_shape',
    'geoid_is_five_digit_county_shape',
    'geoid_is_ten_digit_county_subdivision_shape',
    'geoid_repeated_after_first_structurally_projectable_row',
    'name_blank_after_registered_trailing_trim',
    'lsad_not_two_ascii_decimal_digits_v1',
    'lsad_blank_after_registered_trailing_trim',
    'lsad_is_one_ascii_decimal_digit',
    'lsad_is_two_ascii_alphanumeric_characters_with_a_letter',
    'lsad_token_without_registered_noncohort_authority_v2',
    'would_fail_v1_combined_identity_flags',
)
ROLE_CLASSES=('outside_registered_states','development','confirmation','unresolved_usps_syntax')
ROW_CLASSES=('registered_numeric','other_two_decimal_digits','documented_out_of_target_exception','unresolved')
SOURCE_STOPS={'not_a_zip_local_header','unexpected_zip_member_roster','unexpected_zip_member_type',
              'zip_decoded_size_outside_cap','zip_decoded_size_mismatch','zip_integrity_failed',
              'strict_utf8_schema_failed','gazetteer_header_mismatch','gazetteer_rows_absent',
              'telemetry_row_count_inconsistent','independent_projection_or_telemetry_disagrees',
              'independent_csv_structure_error','invalid_noncohort_lsad_authority'}


class Stop(ValueError):
    pass


def require(flag, code):
    if not flag:
        raise Stop(code)


def file_hash(path):
    with path.open('rb') as file:
        digest=sha256()
        for chunk in iter(lambda:file.read(READ_BLOCK),b''):
            digest.update(chunk)
        return digest.hexdigest()


def check_pin(path,pin):
    require(path.is_file() and not path.is_symlink() and file_hash(path)==pin,'immutable_artifact_pin_differs')


def preflight():
    check_pin(RECOVERY/'SHA256SUMS',RECOVERY_MANIFEST_PIN)
    for line in (RECOVERY/'SHA256SUMS').read_text().splitlines():
        pin,rel=line.split(maxsplit=1)
        path=Path(rel)
        require(not path.is_absolute() and '..' not in path.parts,'immutable_artifact_pin_differs')
        check_pin(RECOVERY/path,pin)
    check_pin(RECOVERY/'RECOVERY_CONTRACT.json',CONTRACT_PIN)
    check_pin(RECOVERY/'parse_recovery_e317.py',RECOVERY_PARSER_PIN)
    check_pin(ROOT/'e317-phase-f-recovery-v2-source.tar.gz',RECOVERY_ARCHIVE_PIN)
    check_pin(ROOT/'e317-phase-f-safe-package.tar.gz',V1_ARCHIVE_PIN)
    check_pin(ROOT/'phase-f-v1/phase-f-safe.json',V1_STOP_PIN)
    original=json.loads((RECOVERY/'v1-reference/SOURCE_DESIGN_E317.json').read_bytes())
    c=json.loads((RECOVERY/'RECOVERY_CONTRACT.json').read_bytes())
    v1=json.loads((ROOT/'phase-f-v1/phase-f-safe.json').read_bytes())
    w=c['next_reviewed_diagnostic_wire']
    require(c['native_execution_approved'] is False and
            c['prior_v1_archive_sha256']==V1_ARCHIVE_PIN and c['prior_v1_safe_stop_sha256']==V1_STOP_PIN and
            c['release']['native_wikidata_requests']==0 and w['single_diagnostic_can_admit_roster'] is False and
            c['authority']['documented_noncohort_lsad_tokens_ready_for_native_use']==[] and
            w['method']=='GET' and w['url']==URL and w['query'] is None and w['request_ranges'] is False and
            w['max_new_head_requests']==0 and w['max_new_get_requests']==1 and w['expected_status']==200 and
            w['known_retained_head_representation_length_bytes']==w['required_response_content_length_bytes']==EXACT_BYTES and
            w['max_encoded_bytes_original']==FILE_LIMIT and w['max_decoded_member_bytes_original']==MEMBER_LIMIT and
            w['allow_credentials_redirects_or_retries'] is False and w['request_timeout_seconds']==TIMEOUT and
            w['max_serial_concurrent_connections']==1 and w['minimum_seconds_between_request_starts']==2 and
            w['headers']==APP_HEADERS and w['hold_successful_wire_body_owner_only_mode']=='0600' and
            w['seal_wire_sha256_before_table_parse'] is True,'frozen_wire_or_release_scope_differs')
    caps=original['caps']; prior=v1['requests']
    require(original['frame']['url']==v1['source_url']==URL and caps['census_file_max_encoded_bytes']==FILE_LIMIT and
            caps['census_member_max_decoded_bytes']==MEMBER_LIMIT and caps['census_total_encoded_bytes']==ORIGINAL_TOTAL_LIMIT and
            [x['method'] for x in prior]==['HEAD','GET'] and caps['census_head']==1 and caps['census_get']==2 and
            prior[0]['content_length']==EXACT_BYTES and prior[1]['response_bytes']==v1['total_response_body_bytes']==EXACT_BYTES and
            v1['Wikidata_metadata_or_body_requests']==0 and v1['status']=='phase_F_stopped' and
            EXACT_BYTES+1<=FILE_LIMIT and v1['total_response_body_bytes']+EXACT_BYTES+1<=ORIGINAL_TOTAL_LIMIT,
            'v1_request_budget_or_caps_differ')
    when=datetime.fromisoformat(prior[-1]['started_utc'])
    require((datetime.now(timezone.utc)-when).total_seconds()>=w['minimum_seconds_between_request_starts'],
            'frozen_serial_request_pacing_not_elapsed')


@contextmanager
def deadline(seconds):
    """Bound the entire native request, including TLS and final delimiter/EOF verification."""
    def alarm(_signum,_frame):
        raise Stop('single_request_timeout')
    if not hasattr(signal,'setitimer'):
        raise Stop('strict_request_deadline_unavailable')
    remaining,period=signal.getitimer(signal.ITIMER_REAL)
    require(remaining==period==0,'strict_request_deadline_unavailable')
    previous=signal.signal(signal.SIGALRM,alarm)
    signal.setitimer(signal.ITIMER_REAL,seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def direct_connection(host,port,seconds):
    # There is no proxy client, netrc, token, cookie, client certificate or redirect path.
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    return HTTPSConnection(host,port,timeout=seconds,context=context)


def bounded_fetch(connection_factory, partial, receipt, clock=monotonic):
    target=urlsplit(URL)
    require(target.scheme=='https' and target.netloc=='www2.census.gov' and not target.query and not target.fragment and
            target.username is None and target.password is None and target.port is None,'frozen_url_scope_differs')
    # Host is supplied by HTTP/1.1. Connection: close makes raw EOF an independent body-length witness.
    headers={**APP_HEADERS,'Connection':'close'}
    digest=sha256()
    start=clock()
    with deadline(TIMEOUT),closing(connection_factory(target.hostname,443,TIMEOUT)) as connection:
        receipt['new_get_attempts']=1
        connection.request('GET',target.path,headers=headers)
        with closing(connection.getresponse()) as response:
            require(type(response.status) is int and 100<=response.status<=599,'invalid_http_status')
            receipt['http_status']=response.status
            require(response.status==200,'unexpected_http_status_or_redirect')
            require(not response.headers.get_all('Content-Range',[]),'partial_content_header')
            require(not response.headers.get_all('Transfer-Encoding',[]),'unsupported_transfer_framing')
            require(response.headers.get_all('Content-Encoding',[]) in ([],['identity']),'unsupported_wire_encoding')
            lengths=response.headers.get_all('Content-Length',[])
            require(len(lengths)==1 and re.fullmatch('[0-9]{1,12}',lengths[0]),'missing_ambiguous_or_invalid_content_length')
            receipt['declared_bytes']=int(lengths[0])
            require(receipt['declared_bytes']==EXACT_BYTES,'declared_representation_length_differs')
            # HTTPResponse.read clips to Content-Length. The fixed non-chunked, close-framed
            # transport instead checks the buffered post-header TLS stream through one extra byte.
            stream=response.fp
            require(stream is not None and not bool(response.chunked),'unsupported_transfer_framing')
            fd=os.open(partial,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'wb') as file:
                require(S_IMODE(os.fstat(file.fileno()).st_mode)==0o600,'owner_only_wire_mode_unavailable')
                while receipt['observed_body_bytes']<EXACT_BYTES:
                    bound=min(READ_BLOCK,EXACT_BYTES-receipt['observed_body_bytes'])
                    chunk=stream.read(bound)
                    require(isinstance(chunk,bytes) and len(chunk)<=bound,'body_byte_budget_exceeded')
                    receipt['observed_body_bytes']+=len(chunk)
                    require(chunk,'truncated_representation')
                    file.write(chunk)
                    digest.update(chunk)
                excess=stream.read(1)
                require(isinstance(excess,bytes) and len(excess)<=1,'body_byte_budget_exceeded')
                receipt['observed_body_bytes']+=len(excess)
                require(not excess,'body_overrun_beyond_declared_representation')
                require(clock()-start<=TIMEOUT,'single_request_timeout')
                file.flush()
                os.fsync(file.fileno())
    require(receipt['observed_body_bytes']==EXACT_BYTES and file_hash(partial)==digest.hexdigest(),'complete_wire_bytes_not_sealed')
    return digest.hexdigest()


def safe_write(directory,name,value):
    payload=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    target=directory/name
    fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as file:
        require(S_IMODE(os.fstat(file.fileno()).st_mode)==0o600,'owner_only_receipt_mode_unavailable')
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())
    return sha256(payload).hexdigest()


def clean_json(value):
    def unique_object(pairs):
        out={}
        for key,item in pairs:
            require(key not in out,'offline_diagnostic_output_not_counts_only')
            out[key]=item
        return out
    return json.loads(value,object_pairs_hook=unique_object)


def nonnegative(value):
    return type(value) is int and value>=0


def sha(value):
    return isinstance(value,str) and bool(re.fullmatch('[a-f0-9]{64}',value))


def validate_diagnostic(result, exitcode, sealed_sha):
    r=clean_json(result)
    require(isinstance(r,dict),'offline_diagnostic_output_not_counts_only')
    mode=r.get('status')
    require(mode in ('diagnostic_parsers_agree','row_predicate_stop','source_stop') and
            r.get('canonical_telemetry_version')=='E317-F-recovery-v2-counts' and r.get('kind')=='one_local_zip_diagnostic' and
            r.get('roster_admitted') is False and type(r.get('native_requests_performed_by_this_program')) is int and
            r['native_requests_performed_by_this_program']==0 and r.get('zip_sha256')==sealed_sha and
            r.get('zip_encoded_bytes')==EXACT_BYTES and exitcode==(0 if mode=='diagnostic_parsers_agree' else 2),
            'offline_diagnostic_authority_or_status_differs')
    member=(r.get('member_decoded_bytes'),r.get('member_sha256'))
    valid_member=nonnegative(member[0]) and 0<member[0]<=MEMBER_LIMIT and sha(member[1])
    if mode=='source_stop':
        require(set(r)==BASE_SCHEMA|{'stop_code'} and r['stop_code'] in SOURCE_STOPS and
                r['independent_parsers_agree'] is None and (member==(None,None) or valid_member),
                'offline_diagnostic_output_not_counts_only')
        return r
    require(valid_member and set(r)==BASE_SCHEMA|COUNT_SCHEMA and r['independent_parsers_agree'] is True,
            'offline_diagnostic_output_not_counts_only')
    numbers=('physical_data_rows','fully_projectable_rows','fatal_rows','geography_rows_emitted','invalid_row_values_emitted')
    require(all(nonnegative(r[k]) for k in numbers) and
            r['physical_data_rows']==r['fully_projectable_rows']+r['fatal_rows'] and
            r['geography_rows_emitted']==r['invalid_row_values_emitted']==0 and
            (r['fatal_rows']==0)==(mode=='diagnostic_parsers_agree'),'offline_diagnostic_output_not_counts_only')
    pred=r['predicate_counts_nonexclusive']
    by_role=r['structurally_wide_row_type_counts']
    require(isinstance(pred,dict) and set(pred)==set(PREDICATES) and
            all(nonnegative(v) and v<=r['physical_data_rows'] for v in pred.values()) and isinstance(by_role,dict) and
            set(by_role)==set(ROLE_CLASSES) and all(isinstance(v,dict) and set(v)==set(ROW_CLASSES) and
                all(nonnegative(n) for n in v.values()) for v in by_role.values()) and
            sum(sum(v.values()) for v in by_role.values())+pred['field_count_not_12']==r['physical_data_rows'],
            'offline_diagnostic_output_not_counts_only')
    return r


def offline_diagnostic(path):
    check_pin(RECOVERY/'parse_recovery_e317.py',RECOVERY_PARSER_PIN)
    result=subprocess.run([sys.executable,'-I','-B',str(RECOVERY/'parse_recovery_e317.py'),str(path)],
                          cwd=RECOVERY,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,check=False)
    return result.returncode,result.stdout


def run(where,preflight_check=preflight,connect=direct_connection,diagnostic=offline_diagnostic):
    # The CLI binds this to the one fixed owner-run directory. No second invocation can reserve it.
    where.mkdir(mode=0o700)
    require(S_IMODE(where.stat().st_mode)==0o700,'owner_only_workspace_mode_unavailable')
    private=where/'owner-only'
    private.mkdir(mode=0o700)
    require(S_IMODE(private.stat().st_mode)==0o700,'owner_only_workspace_mode_unavailable')
    progress={'phase':'F','scope':'single_offline_source_diagnostic','new_head_attempts':0,'new_get_attempts':0,
              'new_wikidata_attempts':0,'roster_admitted':False,'followup_authorized':False,
              'request_method':'GET','registered_url_sha256':sha256(URL.encode()).hexdigest(),
              'expected_wire_bytes':EXACT_BYTES,'encoded_file_cap':FILE_LIMIT,'decoded_member_cap':MEMBER_LIMIT,
              'original_aggregate_encoded_cap':ORIGINAL_TOTAL_LIMIT,'prior_response_bytes':EXACT_BYTES,
              'observed_body_bytes':0,'http_status':None,'declared_bytes':None,
              'wire_sha256':None,'body_retained_owner_only':False,'immutable_parser_called_before_transport_seal':False,
              'immutable_parser_sha256':RECOVERY_PARSER_PIN,'recovery_contract_sha256':CONTRACT_PIN,
              'original_v1_stop_sha256':V1_STOP_PIN}
    partial=private/'.body.partial'
    live=private/'census-gazetteer.owner-only.zip'
    try:
        preflight_check()
        digest=bounded_fetch(connect,partial,progress)
        require(not live.exists(),'owner_only_wire_mode_unavailable')
        partial.rename(live)
        require(S_IMODE(live.stat().st_mode)==0o600 and live.stat().st_size==EXACT_BYTES and file_hash(live)==digest,
                'complete_wire_bytes_not_sealed')
        progress.update(status='transport_sealed',wire_sha256=digest,body_retained_owner_only=True)
        sealed=safe_write(where,'transport-receipt.safe.json',progress)
    except (Stop,OSError,HTTPException,EOFError) as error:
        partial.unlink(missing_ok=True)
        live.unlink(missing_ok=True)
        code=str(error) if isinstance(error,Stop) else ('single_request_timeout' if isinstance(error,TimeoutError) else 'single_transport_unavailable')
        progress.update(status='transport_stop',stop_code=code,wire_sha256=None,body_retained_owner_only=False)
        return safe_write(where,'transport-stop.safe.json',progress)
    try:
        check_pin(where/'transport-receipt.safe.json',sealed)
        require(file_hash(live)==digest,'complete_wire_bytes_not_sealed')
        code,raw=diagnostic(live)
        require(isinstance(raw,bytes) and 0<len(raw)<=16384,'offline_diagnostic_output_not_counts_only')
        result=validate_diagnostic(raw,code,digest)
        check_pin(live,digest)
        result.update(transport_receipt_sha256=sealed,followup_authorized=False,original_v1_stop_sha256=V1_STOP_PIN)
        return safe_write(where,'diagnostic.safe.json',result)
    except (Stop,ValueError,TypeError,OSError,subprocess.SubprocessError) as error:
        code=str(error) if isinstance(error,Stop) else 'offline_diagnostic_unavailable'
        return safe_write(where,'diagnostic-stop.safe.json',{'phase':'F','status':'diagnostic_stop','stop_code':code,
            'roster_admitted':False,'followup_authorized':False,'new_wikidata_attempts':0,
            'transport_receipt_sha256':sealed,'wire_sha256':digest,'body_retained_owner_only':True})


def main():
    if len(sys.argv)!=1:
        raise SystemExit('This scope uses one locked URL and one locked output reservation.')
    try:
        print(run(OUTPUT),flush=True)
    except FileExistsError:
        raise SystemExit('The single diagnostic reservation already exists.') from None


if __name__=='__main__':
    main()
