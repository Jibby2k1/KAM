"""Open only the frozen ordinary PIQA validation key after replaying all seven blind seals."""
from argparse import ArgumentParser
from contextlib import closing
from http.client import HTTPException
from pathlib import Path

from common_e346 import PROTOCOL, ROWS, SOURCE_RECEIPT, STUDY, decode, digest, encode, require
from seal_e346 import READER_PIN, inputs, qualification, read_doc, read_owner
from source_e346 import connect, exact_deadline, git_object_digest, group_members, lock, panel, seal


GOLD_AUTHORITY = 'owner-piqa-pinned-validation-key-only-after-seven-reader-seals'
ENDPOINT = '/ybisk/ybisk.github.io/21edab439af693b961be2f069e8690a88d3b4e37/piqa/data/valid-labels.lst'
GOLD_GIT_ID = '2cec30af5415a24647d70417db4df35c202c6c34'
GOLD_BYTE_COUNT = 3676


def labels(raw):
    require(len(raw) == GOLD_BYTE_COUNT and git_object_digest(raw) == GOLD_GIT_ID,
            'official_validation_label_blob_changed')
    return label_lines(raw, ROWS)


def label_lines(raw, n):
    require(len(raw) == 2*n and raw[-1:] == b'\n', 'author_key_line_framing_changed')
    row = raw[:-1].split(b'\n')
    require(len(row) == n and all(x in {b'0',b'1'} for x in row), 'author_key_values_or_count_changed')
    return [int(v) for v in row]


def one_label_request(config, *, factory=connect):
    host, gold = config['authority'], config['objects']['gold']
    route = '/' + '/'.join((config['author_repo'], config['revision'], gold['path']))
    require(host == 'raw.githubusercontent.com' and route == ENDPOINT and gold['size_bytes'] == GOLD_BYTE_COUNT and
            gold['git_blob_sha1'] == GOLD_GIT_ID, 'frozen_label_request_route_or_git_pin_changed')
    with exact_deadline(), closing(factory(host)) as connection:
        connection.request('GET', route, headers={'Accept-Encoding': 'identity',
                           'User-Agent': 'KAM-PIQA-Author-Validation/1.0', 'Connection': 'close'})
        with closing(connection.getresponse()) as response:
            require(response.status == 200 and not response.headers.get_all('Location', []) and
                    not response.headers.get_all('Content-Range', []) and
                    response.headers.get_all('Content-Encoding', []) in ([],['identity']) and
                    response.headers.get_all('Content-Length', []) in ([],[str(GOLD_BYTE_COUNT)]),
                    'unexpected_author_label_HTTP_status_or_encoding')
            raw = response.read(GOLD_BYTE_COUNT + 1)
    return raw


def replay_seven(args):
    report, _ = read_doc(args.qualification, 32000, args.qualification_sha256)
    scores, wire, replay = qualification(args.results,args.inference,args.e334,args.e314)
    require(replay == report and digest(encode(replay)) == args.qualification_sha256 and
            replay['ordinary_key_reads'] == 0 and replay['reader_receipt_sha256'] == READER_PIN,
            'seven_complete_reader_seals_did_not_replay_before_key')
    return scores, wire, replay


def replay_source(directory):
    source, _ = read_doc(directory / 'source.safe.json', 8000, SOURCE_RECEIPT)
    require(source['status'] == 'author_validation_prompts_qualified' and source['validation_rows'] == ROWS and
            source['validation_key_reads'] == source['training_objects'] == source['test_objects'] == 0 and
            source['independent_grouping_agreed'] is True, 'original_label_free_source_receipt_changed')
    rows = panel(read_owner(directory / 'validation-prompts.owner.jsonl', 520000, source['prompt_blob_sha256']), ROWS)
    require(digest(encode(rows)) == source['official_order_projection_sha256'], 'original_publisher_ordinal_order_changed')
    groups = group_members(rows)
    pinned, _ = read_doc(directory / 'duplicate-groups.owner.json', 32000, source['group_matrix_sha256'])
    require(groups == pinned and len(groups) == source['duplicate_groups'] and
            max(map(len,groups)) == source['max_duplicate_group_rows'], 'independent_label_blind_group_order_changed')
    return source, groups


def obtain_key(args, *, factory=connect):
    replay_seven(args)
    replay_source(args.source)
    args.output.mkdir(mode=0o700)
    try:
        raw = one_label_request(lock(),factory=factory)
        key = labels(raw)
        key_pin = seal(args.output / 'validation-labels.owner.lst',raw)
        status = {'status':'official_PIQA_validation_key_qualified','label_values':len(key),'key_sha256':key_pin,
                  'official_key_git_sha1':GOLD_GIT_ID,'official_key_bytes':GOLD_BYTE_COUNT}
    except (ValueError,OSError,HTTPException):
        status = {'status':'official_PIQA_validation_key_request_stopped','label_values':0}
    summary = {**status,'study':STUDY,'protocol_sha256':PROTOCOL,'source_receipt_sha256':SOURCE_RECEIPT,
               'qualification_sha256':args.qualification_sha256,'native_author_key_GETs':1,
               'training_objects':0,'test_objects':0,'key_output_or_egress':False}
    return seal(args.output / 'key.safe.json',encode(summary)),status['status']


def grade_local(args):
    from grade_metrics_e346 import blind_geometry, grade

    score_rows, wire, runtime = replay_seven(args)
    source, groups = replay_source(args.source)
    expected_chars, expected_tokens = blind_geometry(wire)
    authority, _ = read_doc(args.key / 'key.safe.json', 32000, args.key_receipt_sha256)
    require(authority['status'] == 'official_PIQA_validation_key_qualified' and authority['study'] == STUDY and
            authority['protocol_sha256'] == PROTOCOL and authority['source_receipt_sha256'] == SOURCE_RECEIPT and
            authority['qualification_sha256'] == args.qualification_sha256 and authority['label_values'] == ROWS and
            authority['official_key_git_sha1'] == GOLD_GIT_ID and authority['official_key_bytes'] == GOLD_BYTE_COUNT and
            authority['training_objects'] == authority['test_objects'] == 0 and authority['key_output_or_egress'] is False,
            'owner_local_key_custody_or_answer_authority_changed')
    gold = labels(read_owner(args.key / 'validation-labels.owner.lst', GOLD_BYTE_COUNT, authority['key_sha256']))
    metrics = grade(score_rows,gold,groups,expected_chars,expected_tokens)
    note = {'study':STUDY,'protocol_sha256':PROTOCOL,'status':'complete_matched_ordinary_PIQA_author_validation',
            'source_authority':source,'frozen_reader_seals':runtime,'qualification_sha256':args.qualification_sha256,
            'owner_key_receipt_sha256':args.key_receipt_sha256,'official_key_git_sha1':GOLD_GIT_ID,
            'ordinary_validation_labels_used_owner_only':len(gold),'training_objects':0,'test_objects':0,
            'raw_scores_or_rows_egress':False,'results':metrics}
    return seal(args.output,encode(note))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest='phase',required=True)
    for name in ('fetch-key','grade'):
        phase = phases.add_parser(name)
        inputs(phase)
        for folder in ('qualification','source','output'):
            phase.add_argument('--' + folder, type=Path, required=True)
        phase.add_argument('--qualification-sha256',required=True)
        if name == 'fetch-key':
            phase.add_argument('--authorization',required=True)
        else:
            phase.add_argument('--key',type=Path,required=True)
            phase.add_argument('--key-receipt-sha256',required=True)
    args = cli.parse_args()
    try:
        if args.phase == 'fetch-key':
            require(args.authorization == GOLD_AUTHORITY, 'exact_key_GET_approval_required')
            pin,status = obtain_key(args)
            print(pin)
            raise SystemExit(0 if status == 'official_PIQA_validation_key_qualified' else 2)
        print(grade_local(args))
    except (ValueError,OSError,TypeError,KeyError,RuntimeError):
        raise SystemExit('PIQA label or grading phase stopped at a sealed owner boundary.') from None
