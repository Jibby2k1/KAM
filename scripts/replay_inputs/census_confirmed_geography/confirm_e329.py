"""One exact owner-local Census GET plus two immutable geography projections."""

from hashlib import sha256
import json
import os
from pathlib import Path
from stat import S_IMODE
import sys


HERE = Path(__file__).resolve().parent
E317 = HERE.parent / 'wikidata_statement_revision_e317'
V3 = E317 / 'phase-f-diagnostic-launch-v3'
V2 = E317 / 'phase-f-recovery-v2'
PRIOR = HERE.parent / 'wikidata_alias_revision_source'
TIMEQA = HERE.parent / 'ld12_timeqa_metadata/author-train-metadata.json'
OUT = HERE / 'owner-run-v1'
STUDY = 'kam-e329-census-confirmed-frame-v1'
ZIP_PIN = '6e5745b3e1adf7a1e024a988301d484697e2a0f25b3cf10114eef676f09d5c18'
ZIP_NAME = 'census-gazetteer.owner-only.zip'
PINS = {
    HERE / 'PROSPECTIVE_E329.md': '59dd201c0c22ff261747fb1103c7221f263a9894d31a77c0a6fab68fd98f240f',
    V3 / 'run_diagnostic_e317.py': '064ae00b2d615bfb2717318ea528e6f13fe36c988d2ed303455c0dc2b7c57780',
    V3 / 'owner-run/diagnostic.safe.json': '47c51f885ff9e8c5df164650484282cbbe2f9b29060fcabcbd266f7ea2dc3fb9',
    V3 / 'owner-run/transport-receipt.safe.json': '73450fba7097dad6d77deee1f21917675fcb8c276b2865dd86f6988fa673b3de',
    V3 / 'documented-lsad-with-sensitivity.safe.json': '8df781d43a6651afe01e96b2394398c41b267a9cb7353191fd72e4ce7c8978bb',
    TIMEQA: '96b9c21f50795d1c2177d9295132d7aff34815793c54f1522b848451db031e8f',
}
SOURCE_CLASSES = frozenset(('BL', 'CB', 'CN', 'MB', 'MG', 'UB', 'UC', 'UG', 'CG', 'MT'))


def read_digest(path):
    with path.open('rb') as handle:
        return sha256(handle.read()).hexdigest()


def need(condition, problem):
    if not condition:
        raise ValueError(problem)


def authority():
    for file, digest in PINS.items():
        need(read_digest(file) == digest, 'original_source_authority_pin_changed')
    sys.path[:0] = [str(V3), str(V2)]
    import run_diagnostic_e317 as wire
    wire.preflight()
    from parse_recovery_e317 import member_bytes, inspect_member, official_plan
    from phase_f_e317 import exact_roster, prior_exact, write_private, canonical

    old_path = V3 / 'owner-run/owner-only' / ZIP_NAME
    need(S_IMODE(old_path.stat().st_mode) == 0o600 and not old_path.is_symlink() and
         old_path.stat().st_size == wire.EXACT_BYTES and read_digest(old_path) == ZIP_PIN,
         'original_sealed_owner_source_is_unavailable')
    plan = official_plan()
    reserve = prior_exact(PRIOR, TIMEQA)
    return old_path, wire, (member_bytes, inspect_member, exact_roster, write_private, canonical), plan, reserve


def project(a, b, compiler, plan, reserved_geoids):
    member_bytes, inspect, roster, _, _ = compiler
    need(a == b and sha256(a).hexdigest() == ZIP_PIN, 'diagnostic_and_confirmed_zip_differs')
    frame = plan['frame']
    size = plan['caps']['census_member_max_decoded_bytes']
    left, right = (member_bytes(payload, frame, size) for payload in (a, b))
    need(left == right, 'independent_uncompressed_source_differs')
    left_projection = inspect(left, frame, variant='manual', documented_noncohort_lsad=SOURCE_CLASSES)
    right_projection = inspect(right, frame, variant='csv', documented_noncohort_lsad=SOURCE_CLASSES)
    need(left_projection == right_projection and left_projection.safe['fatal_rows'] == 0 and
         left_projection.safe['physical_data_rows'] == 31_909, 'independent_projection_disagrees_or_fails')
    frozen_eligible = tuple(row for row in left_projection.projected if row[3] in frame['legal_suffix_by_lsad'])
    need(len(frozen_eligible) == 18_271, 'original_numeric_eligibility_differed')
    token_count = sum(record['documented_out_of_target_exception']
                      for record in left_projection.safe['structurally_wide_row_type_counts'].values())
    need(token_count == 7, 'documented_out_of_cohort_count_differed')
    groups, counts, cross, removed_prior = roster(frozen_eligible, frame, set(reserved_geoids))
    need(set(groups) == set(frame['roles']) and all(row['admitted_rows'] == 16 for row in counts.values()),
         'whole_component_roster_scope_differed')
    return groups, {'rows': left_projection.safe['physical_data_rows'], 'outside_numeric_type_rows': token_count,
                    'eligible_numeric_type_rows_before_stripes_and_suffix': len(frozen_eligible),
                    'member_sha256': sha256(left).hexdigest(), 'cohorts': counts,
                    'excluded_shared_name_components': cross, 'excluded_prior_geoid_components': removed_prior}


def run(owner, connect=None):
    previous, wire, compiler, plan, reserve = authority()
    from phase_f_e317 import PhaseFStop

    _, _, _, private_write, canonical = compiler
    owner.mkdir(mode=0o700)
    private = owner / 'owner-only'
    private.mkdir(mode=0o700)
    partial = private / 'confirmation.partial'
    sealed = private / ZIP_NAME
    receipt = {'study': STUDY, 'new_get_attempts': 0, 'new_head_attempts': 0, 'observed_body_bytes': 0,
               'wikidata_requests': 0, 'population_values_read': 0, 'record_ids_or_text_emitted': False,
               'source_sha256_expected': ZIP_PIN, 'roster_admitted': False, 'confirmed_source_committed': False}
    try:
        digest = wire.bounded_fetch(connect or wire.direct_connection, partial, receipt)
        need(digest == ZIP_PIN, 'official_zip_changed')
        partial.rename(sealed)
        receipt['confirmed_source_committed'] = True
        receipt['confirmation_sha256'] = digest
        pin = wire.safe_write(owner, 'transport.safe.json', {**receipt, 'status': 'two_source_reads_ready_for_comparison'})
        groups, summary = project(previous.read_bytes(), sealed.read_bytes(), compiler, plan, reserve['exact_census_geoids'])
        roster_sha = private_write(private, 'roster.json', canonical(groups))
        prior_sha = private_write(private, 'prior-exact-reservations.json', canonical(reserve))
        result = {**receipt, **summary, 'status': 'confirmed_geography_roster', 'two_native_responses_byte_equal': True,
                  'independent_projection_passed': True, 'independent_ranking_passed': True, 'roster_admitted': True,
                  'transport_receipt_sha256': pin, 'owner_roster_sha256': roster_sha,
                  'owner_prior_reservations_sha256': prior_sha,
                  'independent_per_role_owner_roster_sha256': {role: sha256(canonical(entries)).hexdigest()
                                                               for role, entries in groups.items()},
                  'previous_exact_geoid_reservations_available': bool(reserve['exact_census_geoids']),
                  'mapping_authorized_by_this_receipt': False}
        print(wire.safe_write(owner, 'aggregate.safe.json', result))
        return 0
    except (wire.Stop, PhaseFStop, ValueError, OSError) as error:
        partial.unlink(missing_ok=True)
        if isinstance(error, PhaseFStop):
            code = error.code
        else:
            code = str(error) if isinstance(error, (wire.Stop, ValueError)) else 'source_io_failed'
        if not code.isascii() or not all(char in 'abcdefghijklmnopqrstuvwxyz_0123456789' for char in code):
            code = 'source_scope_failure'
        print(wire.safe_write(owner, 'aggregate.safe.json', {**receipt, 'status': 'bounded_scope_stop', 'reason': code}))
        return 2


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('use the fixed no-argument diagnostic command')
    os.umask(0o077)
    raise SystemExit(run(OUT))
