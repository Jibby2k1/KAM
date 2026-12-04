"""Add the completed layer-8 source membership to existing identifier-only exclusions."""

import json

import membership as old
import issue_replication as replication


REPLICATION_RECEIPT = "240159d9d52c94a86af084c68abe0810d8e7fc156d3536234269f1009080e970"
REPLICATION_OWNER = "8d85c66ee2123c6a4e59b34a5cbdbdbadd72368ec8d1c07bdc02bcd65a88faf9"
REPLICATION_KEY = "7763bb9daae388bc0177d831106decff7b2189f5245802747556020616dfe383"
REPLICATION_JOB = "54265381"
REPLICATION_STAGE = "4654186d6f805db6e3a7f279fae48b1b684c7e7967a3eeabba21b1df27dbff86"


def admit_prior_replication(path):
    receipt = json.loads(old.sealed(path / "issuance.safe.json", REPLICATION_RECEIPT, 65536), object_pairs_hook=old.pairs)
    old.require(receipt["study"] == replication.STUDY and receipt["job_id"] == REPLICATION_JOB
                and receipt["stage_sha256"] == REPLICATION_STAGE and receipt["geometry_pass"] is True
                and receipt["reserved_counts"] == [48, 24, 24] and receipt["families_by_position"] == [6]*4
                and receipt["old_confirmation_role_modified"] is False and receipt["confirmation_opened_or_regenerated"] is False
                and receipt["geometry"]["owner_key_sha256"] == REPLICATION_KEY
                and receipt["geometry"]["qualified_unissued_counties"] == 36 and receipt["model_views_issued"] == 864
                and receipt["artifacts"]["replication_orientation_sha256"] == REPLICATION_OWNER,
                "layer-8 source receipt does not prove its exact completed county role")
    raw = old.sealed(path / "replication-owner" / "orientation.private.json", REPLICATION_OWNER, 1 << 20)
    return old.parse_old_family_locators(raw, replication.OWNER_STUDY, 24)


def extend(reserved, new_history, locators, roles, historical_key):
    """Check all new prior handles against prior official geofile identifiers only."""
    old.require(len(reserved) == 96 and len(new_history) == 24 and roles.STUDY == old.CAUSAL_DOMAIN
                and type(historical_key) is bytes and len(historical_key) == 32,
                "incomplete historical or handle authority")
    original_domain = roles.STUDY
    seen = set(reserved)
    try:
        roles.STUDY = replication.ROLE_DOMAIN
        for row in new_history:
            evidence = tuple(locators[number] for number in row.logrecnos)
            old.require(tuple(p.code for p in evidence) == row.codes and tuple(p.logrecno for p in evidence) == row.logrecnos
                        and len({p.code for p in evidence}) == 4 and all(p.county == row.declared_county for p in evidence),
                        "layer-8 locator left its original source family")
            county = row.declared_county
            old.require(county not in seen and roles.opaque(historical_key, "family", county) == row.family,
                        "prior layer-8 source county duplicated an old role or failed its HMAC")
            seen.add(county)
    finally:
        roles.STUDY = original_domain
    old.require(len(seen) == 120, "the four Texas records do not resolve to distinct historical county roles")
    return frozenset(seen)
