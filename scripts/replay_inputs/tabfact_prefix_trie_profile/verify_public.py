"""Verify E161 count-only contents and arithmetic without accessing source token inputs."""
from hashlib import sha256
from pathlib import Path
import json


HERE = Path(__file__).resolve().parent
LOCK = "f6bff3c5e58773121d3a23b0c4dd464d44c64efb5b6e7989271458c164231664"
RESULT = "b35f0c9062acd5ad90753cb7d008cf9bec00f15d78172c3bbbcd21feefd743c9"
EXPECTED = {"README.md", "PROTOCOL.md", "protocol.json", "execution-lock.json", "profile.py",
            "aggregate-v1.json", "verify_public.py", "SHA256SUMS"}


def require(ok, error):
    if not ok:
        raise ValueError(error)


def load(file):
    return json.loads((HERE / file).read_bytes())


def digest(file):
    return sha256((HERE / file).read_bytes()).hexdigest()


def main():
    require({p.name for p in HERE.iterdir()} == EXPECTED, "Unexpected raw data or package file")
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, file = line.split(None, 1)
        require(digest(file) == expected, "Packaged byte mismatch")
    data = load("aggregate-v1.json")
    lock = load("execution-lock.json")
    cfg = load("protocol.json")
    require(digest("aggregate-v1.json") == RESULT and digest("execution-lock.json") ==
            data["execution_lock_sha256"] == LOCK and lock["frozen_before_source_tokens_opened"] and
            all(digest(k) == v for k,v in lock["source_sha256"].items()), "Wrong study, source lock or aggregate")
    require(data["no_model_outcomes_labels_or_gpu_timing_opened"] and
            data["generated_fixture"]["explicit_prefix_set_rosters"] == 16383 and
            data["source_geometry_sha256"] == cfg["prior_geometry_sha256"], "Wrong data or fixture scope")
    for phase,pins in cfg["phases"].items():
        r = data["phases"][phase]
        require(data["frozen_phase_commitments"][phase] == pins["sha256"] and
                all(r[k] == pins[k] for k in ("tables","views","b4","b2")) and
                r["ancestry_arrays_verified"] == pins["views"] and
                r["previous_padded_arithmetic_reproduced"], "Frozen token geometry changed")
        require(r["whole_table_dispatches"] == r["tables"]+r["b4"]+r["b2"], "Wrong current call proxy")
        ref = r["unpadded_work"]["whole_table_cut_once"]
        ideal = r["unpadded_work"]["ideal_table_trie"]
        for k,v in ideal.items():
            require(1-v/ref[k] == r["ideal_savings_over_resident_table_once"][k] and
                    v == min(d[k] for d in r["unpadded_work"].values()), "Inconsistent exact-work report")
        for choices in r["sibling_chunk_schedules"].values():
            for flag,schedule in choices.items():
                calls = schedule["b1_calls"]+schedule["b2_calls"]+schedule["b4_calls"]
                require(calls == schedule["dispatches"] == r["tables"]+schedule["post_cut_dispatches"] and
                        calls/r["whole_table_dispatches"] == schedule["over_current_dispatch_ratio"] and
                        ideal["positions"] <= schedule["padded_positions"] and
                        ideal["query_key_pairs"] <= schedule["padded_query_key_pairs"], "Wrong dispatch work")
                if flag == "equal_length_siblings":
                    require(ideal["positions"] == schedule["padded_positions"] and
                            ideal["query_key_pairs"] == schedule["padded_query_key_pairs"], "Equal-length padding")
    held = data["phases"]["held"]
    require(held["unpadded_work"]["whole_table_cut_once"] == {"positions":53258,"query_key_pairs":21524290} and
            held["unpadded_work"]["ideal_table_trie"] == {"positions":43689,"query_key_pairs":17000342} and
            held["sibling_chunk_schedules"]["64"]["equal_length_siblings"]["dispatches"] == 925,
            "Main held exact work differs")
    require(data["routine_replay_checks"] == {"total_logical_position_reduction":True,
            "total_logical_pair_reduction":True,"constrained_dispatch_budget":False} and
            data["routine_replay_promising_under_fixed_rule"] is False, "Different preregistered decision")
    print("E161 exact work, ancestry commitments, and dispatch boundary verified.")


if __name__ == "__main__":
    main()
