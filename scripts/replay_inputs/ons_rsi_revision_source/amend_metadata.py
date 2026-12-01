"""Attest a publisher-delayed successor without moving the registered E175 edition."""
from datetime import timezone
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from acquire import (PLAN, ROOT, RECEIPTS, Transfer, check_page, check_pins, day_display,
                     digest, load, need, parse_archive, publication_name, seal)


def main():
    check_pins('receipts/panel-lock.json')
    check_pins('receipts/metadata-amendment-lock.json')
    amend = load('chronology-amendment-v2.json')
    initial_stop = RECEIPTS / 'independent-metadata-stop.json'
    need(digest(initial_stop.read_bytes()) == amend['unchanged_v1_stop_sha256'], 'original source stop changed')
    need(not (ROOT / 'native-private').exists() and not (RECEIPTS / 'pre-native-lock.json').exists(), 'native files opened prematurely')
    source = ROOT / 'publisher-metadata-private'
    new = ROOT / 'publisher-metadata-amend-v2-private'
    new.mkdir(mode=0o700)
    archive_path = source / 'archive.html'
    prior = load('receipts/independent-metadata-stop.json')
    archive = archive_path.read_bytes()
    need(digest(archive) == prior['archive_html_sha256'], 'original archive metadata changed')
    rows = parse_archive(archive)
    api = Transfer(prior['cumulative_downloaded_body_bytes'])
    born = amend['only_affected_release_day']
    old_next = amend['declared_successor_day_still_on_prior_release_entries']
    actual = amend['actual_successor_day']
    metadata_cap = PLAN['metadata_object_cap_bytes']
    records, extra_sources = [], []

    def load_entry(ref, date, kind, prior_capture):
        suffix = publication_name(ref).replace(' ', '').lower()
        exact_url = PLAN['release_root'] + suffix + ('timeseries' if kind == 'timeseries' else '')
        name = f'{kind}-{date}.html'
        if not prior_capture:
            return api.get(exact_url, new / name, metadata_cap)
        path = source / name
        raw = path.read_bytes()
        return raw, {'url': exact_url, 'path': str(path.relative_to(ROOT)), 'bytes': len(raw), 'sha256': digest(raw)}

    try:
        indices = {}
        for i, row in enumerate(rows):
            indices.setdefault(row[0].date().isoformat(), []).append(i)
        need(old_next not in indices, 'publisher archive shows release at the originally scheduled successor day')
        for block in PLAN['blocks']:
            for issued, ref, frozen_next in block['editions']:
                late = issued == born
                observed = actual if late else frozen_next
                display_next = old_next if late else frozen_next
                idx, = indices[issued]
                after_idx, = indices[observed]
                previous, closed = rows[idx], rows[after_idx]
                need(idx == after_idx + 1 and all(piece[1] == 'Scheduled update/revision' and piece[0].strftime('%H:%M') == PLAN['publisher_time_local']
                         for piece in (previous, closed)), 'archive rows lack consecutive publisher-clock match')
                need(set(previous[2]) == set(closed[2]) == set(PLAN['types']), 'source format links differ')
                version, = {o['version'] for o in closed[2].values()}
                need({o['version'] for o in previous[2].values()} == {version-1}, 'closed version is not the immediate next archive row')
                if late:
                    need(version == amend['required_unchanged_archive_version'] and ref == amend['unchanged_reference_through'], 'amended entry has wrong immutable edition')
                issued_at = previous[0].replace(tzinfo=ZoneInfo(PLAN['timezone']))
                record = {'block':block['name'],'version':version,'declared_release_day':issued,'reference_through':ref,
                          'published_local':issued_at.isoformat(),'published_utc':issued_at.astimezone(timezone.utc).isoformat(),
                          'superseded_day':observed,'declared_next_release_day':display_next,'native_objects':closed[2], 'release_entries':{}}
                for kind in ('timeseries','general'):
                    raw, pointer = load_entry(ref, issued, kind, prior_capture=not late)
                    pointer['machine_readable_stamp_agrees_if_present'] = check_page(raw, (issued, ref, display_next), kind)
                    if not late:
                        a, = [p for p in prior['metadata_records'] if p['issue_date']==issued]
                        need(pointer['sha256'] == a['two_publisher_release_entries'][kind]['sha256'], 'v1 metadata envelope changed')
                    record['release_entries'][kind] = pointer
                records.append(record)
        for kind in ('timeseries', 'general'):
            mature_ref = amend['successor_reference_month']
            successor_reroute = amend['successor_next_release_day']
            raw, provenance = load_entry(mature_ref, actual, kind, prior_capture=False)
            check_page(raw, (actual, mature_ref, successor_reroute), kind)
            text = ' '.join(BeautifulSoup(raw,'html.parser').stripped_strings)
            need(re.search(r'Previous date\s+' + re.escape(day_display(old_next)) + r'\s+7:00am', text, re.I)
                 and 'quality assurance' in text.casefold(), 'successor release does not attest delay and prior clock')
            extra_sources.append(provenance)
        raw, proof = api.get(amend['independent_qa_notice'], new / 'dated-bulletin-qa-notice.html', metadata_cap)
        soup = BeautifulSoup(raw, 'html.parser')
        text = ' '.join(soup.stripped_strings)
        need(re.search(r'originally scheduled for Friday 22 August at 07:00', text, re.I)
             and re.search(r'will now be published on Friday 5 September at 07:00', text, re.I)
             and 'quality assurance' in text.casefold(), 'independent dated bulletin does not attest changed clock')
        extra_sources.append(proof)
        need(len(records) == 8 and len({record['version'] for record in records}) == 8, 'amended metadata does not cover all exact eight editions')
    except Exception as err:
        seal('receipts/metadata-amendment-stop.json', {'stage':'metadata-amendment-v2','type':type(err).__name__,
             'reason':str(err),'metadata_bytes':api.total,'new_metadata_requests':api.request_count,'native_opened':False})
        raise
    receipt = {'status':'metadata_admitted','chronology_amended_before_native':True,'native_opened':False,
               'metadata_bytes':api.total,'v1_metadata_consumed_bytes':prior['cumulative_downloaded_body_bytes'],
               'new_metadata_requests':api.request_count,'records':records,'amendment_source_objects':extra_sources,
               'amendment_commitment_sha256':digest((ROOT/'chronology-amendment-v2.json').read_bytes()),
               'archive':{'url':PLAN['archive'],'path':str(archive_path.relative_to(ROOT)), 'bytes':len(archive),'sha256':digest(archive)}}
    print('Amended metadata seal',seal('receipts/metadata-qualification.json', receipt),len(records),api.total)


if __name__=='__main__':
    main()
