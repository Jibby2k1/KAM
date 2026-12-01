"""Check the E168 count-only release's hashes, denominator and interpretation scope."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def main():
    manifest = read("publication-manifest.json")
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
    assert actual == set(manifest["sha256"]) | {"publication-manifest.json"}
    assert all(sha(p) == want for p, want in manifest["sha256"].items())
    protocol = read("protocol.json")
    grade = read("grade-plan.json")
    census = read("source-counts.json")
    result = read("stratum-aggregate.json")
    reproductions = read("independent-replay.json")
    assert grade["blind_source_counts_sha256"] == result["source_counts_sha256"] == sha("source-counts.json")
    assert grade["ordered_category_sha256"] == result["ordered_category_sha256"] == census["ordered_category_sha256"]
    assert result["private_rows_exported"] == census["raw_rows_exported"] == census["model_result_files_read"] == 0
    assert result["verified_scored_checkpoints"] == 7
    assert result["e164_source_rows_and_token_lengths_exact"] == protocol["rows"] == census["rows"] == 5153
    assert all(value for value in reproductions.values())
    assert sum(item["rows"] for item in census["strata"].values()) == 5153
    assert sum(item["exact_source_groups"] for item in census["strata"].values()) == 5151
    assert result["source_only_excluded"] == census["strata"]["crossing_or_unsupported"]
    assert result["source_only_excluded"]["rows"] == 67
    assert set(result["strata"]) == set(grade["eligible_scored_strata"])
    assert all(row["rows"] == census["strata"][key]["rows"] for key, row in result["strata"].items())
    primary = result["primary_descriptive_difference"]
    acc = primary["full_minus_local_word_accuracy"]
    loss = primary["local_minus_full_word_nll"]
    assert acc["descriptive_95"][0] < 0 < acc["descriptive_95"][1]
    assert loss["descriptive_95"][0] > 0 and all(x > 0 for x in loss["paired_seed_values"])
    print("E168 count-only package, denominators and replay checks verified.")


if __name__ == "__main__":
    main()
