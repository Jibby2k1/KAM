"""Write the prospective authentication, acquisition, and source-only qualification lock."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parent / 'kam-debian-public-main-replay-01/main'


def pinned(path, expected):
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == expected, path.name
    return json.loads(payload)


def main():
    ref = {
        'original_signed_index_inventory': '71501e7556ea7880bb360bfe1636b365bdead25cce5bcdc5565633c5e85f30cb',
        'original_main_plan': '7c7cc9ba1efa5fcefebeefcec64a17080c76ede594dcc4b4f7bc091420e2a325',
        'original_main_source_receipt': 'd07a304c808494426a7cbff977fcbe0f8c5fd5d868b9821914b4e2ee9c84f567',
        'original_materialization_receipt': '2bb581635961ff9b0a27567462176d24683c14785fd8b3011c5af1300ece2289',
        'prior_six_edge_roles_source': '15cb390acaad851aaf58c3dae0192029f603b9cbfb7b4302ec43be0909ecefa0',
        'original_parser_source': 'c2172d32e7b7469185bddf825a1db12fa919f44fb0b264b7949486e83c7e3f61',
        'later_release_only_receipt': '7a76183412eb5acb9f2a25a1ed1b3e52e15bd8de3b438450cfe609927f4e7f5b',
        'relaxed_topology_receipt': 'c51c4508c6c549e95dcc61d3a07ec97f4a92e4b7961c1f9d619e7330a78cedc8',
        'bookworm_release_receipt': 'c47b8166a3a2747e35b8f175a112a3ef6e7d060ccd9b82fc4efb7daf05b0d173',
        'bookworm_o05_source_receipt': '73f07996fc4d7087c4ca3a403341cd1120c4a7c1f14b0797874f818ef17b9df4',
        'bookworm_o05_cached_sid_replay': 'd586f601ce1d431a2031d78a9dd948f1b3217d4247fd1b568a18972db961f634',
    }
    old = pinned(MAIN/'snapshots/signed-budget.json', ref['original_signed_index_inventory'])
    base = pinned(MAIN/'plan.json', ref['original_main_plan'])['plan_time_groups']['evaluation']
    later = pinned(ROOT.parent/'kam-debian-later-release-only/aggregate-receipt.json',ref['later_release_only_receipt'])
    topology = pinned(ROOT.parent/'kam-debian-relaxed-control-topology/aggregate-receipt.json',ref['relaxed_topology_receipt'])
    bookworm = pinned(ROOT.parent/'kam-debian-bookworm-release/aggregate-receipt.json',ref['bookworm_release_receipt'])
    early = pinned(ROOT.parent/'kam-debian-bookworm-o05-source/aggregate-receipt.json',ref['bookworm_o05_source_receipt'])
    assert old['budget_passed'] and bookworm['signed_metadata_identity_passed'] and early['o05_early_source_gate_passed']
    assert topology['fully_authenticated_maximum'] == 5
    assert later['retained_old_edges_one_based'] == [1, 7]
    registered = {(record['requested_import'],record['codename']):record for record in old['releases']}
    registered.update({(record['requested_import'],record['codename']):record for record in later['signed_release_pins']})
    for old_request, record in zip(base[4:6], bookworm['authenticated_bookworm_release_pins'], strict=True):
        registered[old_request,'bookworm'] = record
    times = {'O01':base[:2], 'O05':base[4:6], 'O07':base[6:8],
             'P1':['20260606T000000Z','20260613T000000Z'],
             'P2':['20260718T000000Z','20260725T000000Z'],
             'R2':['20261017T000000Z','20261024T000000Z']}
    index_paths = ('main/binary-amd64/Packages.xz','main/source/Sources.xz')
    alternate_identities, all_sid_effective, all_sid_release = set(), [], []
    controls_by_block, object_rows, blocks = {}, {}, {}
    for name, requested in times.items():
        code = 'bookworm' if name == 'O05' else 'trixie'
        sid = [registered[t,'sid'] for t in requested]
        alt = [registered[t,code] for t in requested]
        block_ids = set()
        for active, control in zip(sid,alt,strict=True):
            assert active['signers'] and control['signers']
            assert active['effective_import'] == control['effective_import']
            block_ids.add('envelope:'+control['inrelease_sha256'])
            block_ids.update('index:'+p['sha256'] for p in control['indexes'].values())
        assert not alternate_identities & block_ids
        alternate_identities.update(block_ids)
        controls_by_block[name] = sorted(block_ids)
        all_sid_effective.extend(r['effective_import'] for r in sid)
        all_sid_release.extend(r['signed_release_date'] for r in sid)
        blocks[name] = dict(requested_utc_cutoffs=requested, alternate_codename=code, sid_endpoints=sid, alternate_endpoints=alt)
        for row in sid + alt:
            assert tuple(sorted(row['indexes'])) == index_paths
            for index_path, part in sorted(row['indexes'].items()):
                digest, length = part['sha256'], part['bytes']
                if digest in object_rows:
                    assert object_rows[digest]['bytes'] == length and object_rows[digest]['index_path'] == index_path
                    object_rows[digest]['blocks'].append(name)
                    continue
                route = f"/archive/debian/{row['effective_import']}/dists/{row['codename']}/{index_path}"
                location = ('registered_cache' if digest in old['indexes_by_sha256'] else
                            'bookworm_o05_cache' if digest in {r['sha256'] for r in early['verified_bookworm_indexes'].values()} else 'authorized_new')
                object_rows[digest] = dict(bytes=length,index_path=index_path,exact_archive_path=route,location=location,blocks=[name])
    for row in object_rows.values():
        row['blocks'] = sorted(set(row['blocks']))
    assert len(set(all_sid_effective)) == len(set(all_sid_release)) == 12
    assert sorted(all_sid_effective) == all_sid_effective and sorted(all_sid_release) == all_sid_release
    fetch = {digest: row for digest,row in object_rows.items() if row['location']=='authorized_new'}
    new_bytes = sum(row['bytes'] for row in fetch.values())
    assert len(fetch) == 16 and new_bytes == 174_979_840
    assert bookworm['exact_signed_index_cost_on_identity_pass']['existing_retained_schedule_signed_index_bytes'] == new_bytes
    plan = dict(
        protocol='kam-ld-debian-six-joint-source-qualification-v1',
        scope='Source-only fixed joint qualification. No synopses, authored questions, outcome rows, episodes, model inputs, oracle outputs, training, substitutions, or acquisition outside the manifest.',
        reference_receipt_sha256=ref, fixed_blocks_in_capture_order=list(times), block_signed_pins=blocks,
        alternate_provenance_identities_by_block=controls_by_block, sid_effective_import_count=12,
        sid_distinct_signed_publication_date_count=12,
        source_index_objects_by_sha256=object_rows,
        bounded_acquisition=dict(official_host='snapshot.debian.org', authorized_new_objects=16,
            authorized_signed_compressed_bytes=new_bytes, hard_actual_http_response_header_body_cap_bytes=178_000_000,
            max_response_header_bytes=16000, max_requests_per_object=2, retries_per_request=0,
            permitted_redirect='One same-host HTTPS content-addressed path, named only by exact signed SHA-256 or fixed authorized basename, with transport and signed content verification.',
            path_substitutions_permitted=False),
        accepted_parser='Reparse Packages independently for exact Version agreement and require all admitted actual-amd64 keys to have unique package/version/source and exact matching Source version in signed Sources. Architecture all excluded. Names/Versions are used only in memory and Version values interned for equality.',
        grouping_and_exclusions='Start with all original signed Sources from the prior fit/development/evaluation boundary and origin-group normalization. Replay and hash-check prior registered fit/development observation and evaluation-role protected sets using old groups before extending. Coalesce additionally using all six blocks’ signed Sources including Bookworm. Map all old observed fit/dev families to the final groups and exclude them from every target, sham, and auxiliary role. Exclude original registered evaluation role families from new auxiliary banks. Reselect O01/O07 with final groups and current six-block joint constraints.',
        role_eligibility='Per fixed pair, target is a genuinely changed exact Sid main/amd64 binary Version from unchanged Source package, with a same-binary alternate control also having exact identical Version and Source at both endpoints, a coalesced source-family match, and a Version distinct from both Sid endpoints. Same-block sham is any other genuinely changed Sid binary Version whose coalesced source family differs. Typed alternate controls can use Trixie within-pair envelope-change only if exact selected Version and Source are stable. No role family can be counted twice globally.',
        auxiliary_eligibility='A group is eligible for one background record in a block when at least one admitted Sid or exact alternate key has both its Version and Source unchanged across the pair. No auxiliary family can be shared with any role or another block. One record per family. Source-only counts need no query or case construction.',
        decision=dict(required_role_pairs_each_block=43, required_unique_background_families_each_block=128,
                      minimum_total_role_pairs=258, blocks_required=6, no_tuning_on_failure=True,
                      primary='Exact grouped unit-capacity assignment over 6×3 target, sham, and auxiliary slots. Check all Hall subsets independently. Report exact maximum balanced role floor at fixed 128 auxiliary families per block, per-block eligible counts and deterministic realized aggregate witness, plus a valid aggregate upper bound. For infeasibility report a binding Hall obstruction or a simpler independently checked upper bound.',
                      concentration='Report per-block counts, maximum share and imbalance of the realized role witness, plus per-block source-only local upper capacities. Any additional aggregate witness optimization must preserve all six readiness constraints and remain separately labeled.'),
    )
    path = ROOT/'plan.json'
    with path.open('x') as out:
        out.write(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    print(sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
