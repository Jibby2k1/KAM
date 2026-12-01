"""Verify the count-only E171 native mask staging package."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT/path).read_bytes())


def pin(path):
    return sha256((ROOT/path).read_bytes()).hexdigest()


def main():
    manifest=read("publication-manifest.json")
    files={path.name for path in ROOT.iterdir() if path.is_file()}
    assert files == set(manifest["sha256"])|{"publication-manifest.json"}
    assert all(pin(name)==sha for name,sha in manifest["sha256"].items())
    source=read("source-receipt.json")
    audit=read("locator-audit.json")
    protocol=read("protocol.json")
    assert source["builder_sha256"]==pin("build_wire.py")
    assert source["mask_protocol_sha256"]==pin("protocol.json")
    assert audit["source_receipt_sha256"]==pin("source-receipt.json")
    assert protocol["rows"]==source["rows"]==source["groups"]==384
    assert source["qualified_roster_pair_commitment"]==protocol["qualified_roster_pair_commitment"]
    assert source["within_16_token_bucket_and_equal_width"] and source["carriers_tokens_preserved"]
    assert source["private_scorer_role_separate"]
    assert sum(x["rows"] for x in source["width_buckets"])==384
    assert sum((x["rows"]+7)//8 for x in source["width_buckets"])==50
    assert source["mask_span_width_counts"]=={"1":293,"2":91}
    assert source["input_context_le_32"]==0 and source["target_tokens"]==475
    assert source["normalized_overlap_E164_rows"]==0
    assert audit["same_original_tokens_by_direct_tokenizer_file"]==384
    assert audit["padded_source_mask_roundtrips"]==768 and audit["target_predecessor_positions_preserved"]==950
    for item in source["selected_key_collateral"].values():
        assert item["outside_lexeme_chars"]==384 and item["outside_nonspace_chars"]==0
    assert source["source_outcome_or_model_score_files_opened"]==source["gpu_actions"]==audit["hpg_calls"]==0
    print("Verified E171 blinded native mask staging counts and privacy boundary.")


if __name__=="__main__":
    main()
