"""Generated-only end-to-end fixture for the bounded metadata decision."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from age_prefilter import audit, disjoint_representatives, title_key


def page(pid, **fields):
    return {"query": {"pages": [{"pageid": pid, "ns": 0, "revisions": [fields] if fields else []}]}}


def category(rows):
    return {
        "continue": {"cmcontinue": "generated fixture", "continue": "-||"},
        "query": {"categorymembers": [{"pageid": pid, "ns": 0, "title": title} for pid, title in rows]},
    }


class FixtureSession:
    def __init__(self, plan, prior, lock, mode):
        self.attempts = Counter(category=0, age=0, endpoint=0)
        self.body_bytes = {"wire_body_bytes": 0, "decoded_body_bytes": 0}
        self.plan, self.prior, self.lock, self.mode = plan, prior, lock, mode

    def query(self, stage, params):
        self.attempts[stage] += 1
        if stage == "category":
            assert params == self.plan["category_query"]
            count = 5 if self.mode == "quota" else 15
            rows = [(21, "Collision"), (11, "Collision"), (22, "old (disambiguation)")]
            rows.extend((pid, f"Fresh {pid}") for pid in range(100, 100 + count))
            return category(rows), "a" * 64
        pid, date = int(params["pageids"]), params["rvstart"]
        assert pid >= 100
        if stage == "age":
            assert not self.lock.exists() and date == self.plan["age_cutoff"]
            assert params["rvprop"] == "ids|timestamp"
            if self.mode == "warning":
                return {"warnings": {"scope": "generated fixture"}}, "b" * 64
            if pid == 100:
                return page(pid), "b" * 64
            return page(pid, revid=pid, parentid=pid-1, timestamp=date), "b" * 64
        assert self.lock.is_file()
        assert params["rvprop"] == "ids|timestamp|size|sha1"
        tag = "early" if (pid - 101) % 2 == 0 else "late"
        assert pid == 101 + (self.attempts[stage] - 1) // 2
        idx = (self.attempts[stage] - 1) % 2
        assert date == self.plan["cohorts"][tag][idx]
        if self.mode == "rate":
            raise self.prior["Stop"]("http_429")
        right = idx == 1 and (tag == "early" or self.mode == "pass")
        return page(pid, revid=pid + right, parentid=pid-1, timestamp=date if right else self.plan["age_cutoff"],
                    sha1=("1" if right else "0") * 40, size=100 + right), "c" * 64


def check(plan, prior):
    old = [(11, "old")]
    assert title_key(" ＯＬＤ_ (Disambiguation) ") == "old"
    assert title_key("Nonterminal (disambiguation) phrase") == "nonterminal (disambiguation) phrase"
    assert disjoint_representatives(old, [(21, "bridge"), (11, "bridge"), (22, "old"), (23, "fresh"), (24, "fresh")]) == (
        [23], {"old_overlap_groups": 1, "old_overlap_rows": 3, "disjoint_unique_groups": 1, "disjoint_duplicate_rows": 1}
    )
    for mode in ("pass", "quota", "warning", "rate", "low_change"):
        with TemporaryDirectory() as tmp:
            locked = Path(tmp) / "selection.json"
            session = FixtureSession(plan, prior, locked, mode)
            result = audit(plan, prior, old, session, locked)
            assert result["source_metadata_advance_gate"] == (mode == "pass")
            did_freeze = mode in ("pass", "rate", "low_change")
            assert result["age_prefilter_gate"] == did_freeze == locked.is_file()
            if did_freeze:
                assert result["age_screen_counts"] == {
                    "visible": 12, "missing_page": 0, "no_revision_at_cutoff": 1, "hidden_or_incomplete_fields": 0
                }
            expected_stop = {
                "pass": None, "quota": "insufficient_age_qualified_groups",
                "warning": "unexpected_api_instruction", "rate": "http_429", "low_change": None,
            }
            assert result["stop_code"] == expected_stop[mode]
            assert result["stage_attempts"]["endpoint"] == (24 if mode in ("pass", "low_change") else int(mode == "rate"))
