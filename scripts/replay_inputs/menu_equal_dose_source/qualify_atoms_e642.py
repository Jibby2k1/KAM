"""Check the exact prospective E638 atom inventory without compiling any family roster."""

import argparse
from collections import Counter
import json
from pathlib import Path

PROSPECT_PIN = "d20ce0d73257f47a15847ad5b0bb4c757ca50d66c195a81c02e3e440c0a9783a"
E631_PIN = "119559671fbdc27e49ee80a7136a7814ad82efe902cef1de2b3c247aa72d26ee"
E632_PIN = "409567af5fa5263877eacec4ccc6c8565bba7d020bb3ffd0a93e71b3816c24be"


def ids(engine, text):
    return tuple(engine.encode(text, add_special_tokens=False).ids)


def main():
    from e631 import tokenizer_canary_e631 as codec

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("e631", "e638", "prior-root", "e623-safe", "e632-safe", "tokenizer", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    a631 = json.loads(codec.read_pin(a.e631, E631_PIN, 65_536))
    a638 = json.loads(codec.read_pin(a.e638, PROSPECT_PIN, 65_536))
    prior = json.loads(codec.read_pin(a.e632_safe, E632_PIN, 262_144))
    codec.require(prior.get("stage_sha256") == a638["e632_stage_sha256"]
                  and prior.get("role") == "assessment"
                  and prior.get("classification") == "menu-following" and prior.get("stock_pass") is True
                  and prior.get("technical_pass") is True, "matching-positive-parent")
    prior_aliases, prior_words = codec.source_inventory(a631, a.prior_root, a.e623_safe)
    tok = codec.tokenizer(a631, a.tokenizer)
    generic_alias = tuple(a631["fixture"]["aliases"])
    generic_words = tuple(a631["fixture"]["codes"])
    prior_aliases.update(map(int, generic_alias))
    prior_words.update(generic_words)
    for value in a631["roles"].values():
        lo, hi = value["prefix_inclusive"]
        prior_aliases.update(int(str(i) + "7") for i in range(lo, hi + 1))
        prior_words.update(value["codes"])
    prior_codes = {token[0] for w in prior_words if len(token := ids(tok, " " + w)) == 1}
    codec.generic_check(tok, a631, generic_alias, generic_words)
    emitted = {}
    any_failure = False
    for role in ("commissioning", "assessment"):
        cfg = a638["roles"][role]
        lo, hi = cfg["prefix_inclusive"]
        aliases = [str(i) + a631["geometry"]["drawer_constant_tail"] for i in range(lo, hi + 1)]
        words = cfg["code_roster"]
        word_tokens = {w: ids(tok, " " + w) for w in words}
        current_singles = {value[0] for value in word_tokens.values() if len(value) == 1}
        distinct_singles = sum(len(value) == 1 for value in word_tokens.values()) == len(current_singles)
        failures = Counter()
        alias_checks, word_checks = 0, 0
        for alias in aliases:
            try:
                codec.generic_check(tok, a631, (alias, generic_alias[0]), generic_words)
                alias_checks += 1
            except ValueError as error:
                failures[str(error)] += 1
        for word in words:
            try:
                codec.generic_check(tok, a631, generic_alias, (word, generic_words[0]))
                word_checks += 1
            except ValueError as error:
                failures[str(error)] += 1
        counts = {
            "registered_aliases": len(aliases), "registered_code_surfaces": len(words),
            "standalone_single_continuation_codes": len(current_singles),
            "generic_atom_crossover_passed_aliases": alias_checks, "generic_atom_crossover_passed_codes": word_checks,
            "prior_full_alias_overlap": len(prior_aliases.intersection(map(int, aliases))),
            "prior_code_surface_overlap": len(prior_words.intersection(words)),
            "prior_single_continuation_id_overlap": len(prior_codes.intersection(current_singles)),
            "duplicate_current_single_id": not distinct_singles,
            "generic_atom_failure_counts": dict(failures),
        }
        any_failure |= any(counts[key] for key in ("prior_full_alias_overlap", "prior_code_surface_overlap",
                                                  "prior_single_continuation_id_overlap", "duplicate_current_single_id"))
        any_failure |= len(current_singles) != len(words) or word_checks != len(words) or alias_checks != len(aliases)
        emitted[role] = counts
        prior_aliases.update(map(int, aliases))
        prior_words.update(words)
        prior_codes.update(current_singles)
    data = {
        "study": "kam-e638-menu-equal-dose-v1", "status": "registered-source-qualification-stop" if any_failure else "source-qualified",
        "registration_sha256": PROSPECT_PIN, "e631_registration_sha256": E631_PIN, "e632_assessment_sha256": E632_PIN,
        "scope": "registered atoms against fixed off-roster fixtures only",
        "family_roster_drawn": False, "model_scores_or_weights_opened": False,
        "role_authorized": False, "roles": emitted,
    }
    with a.output.open("x") as f:
        f.write(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
