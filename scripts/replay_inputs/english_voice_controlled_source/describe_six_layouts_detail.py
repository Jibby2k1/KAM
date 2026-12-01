"""Count exact layout exclusions before morphology matching; never emit examples."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_controlled import normalized, prepare_native, protocol


def describe(folder):
    spec = protocol()
    audit, config, documents, excluded, _ = prepare_native(folder.resolve(), spec)
    counts = Counter()
    allowed_ancillary = {"advmod", "obl", "discourse", "punct"}
    for document, (_, parsed, xpos) in documents.items():
        if document in excluded:
            continue
        for sent, tokens, multiword in parsed:
            child = audit.geometry_children(tokens)
            for verb in tokens:
                if (verb.tag != "VERB" or verb.lemma == "_" or not verb.form.isalpha() or verb.head != 0
                        or xpos[sent][verb.pos] != "VBD" or not {"VerbForm=Fin", "Tense=Past"} <= set(verb.features)):
                    continue
                voice = audit.voices(verb, child)
                if voice is None or not voice[0]:
                    continue
                _, a, b, by, _ = voice
                support, _ = audit.source_geometry(verb, a, b, by, tokens, child, multiword, config)
                if support is None or multiword or any(w.tag in ("PRON", "AUX") or (w.tag == "VERB" and verb.pos != w.pos)
                            or w.label == "neg" or "Polarity=Neg" in w.features
                            or normalized(w.form) in spec["active_source_rules"]["negators"] for w in tokens):
                    continue
                sa, sb, _, first, _ = support
                scaffold = sorted(sa) + [verb.pos] + sorted(sb)
                last = tokens[-1]
                counts["eligible_before_whole_sentence_layout"] += 1
                if a.tag not in ("NOUN", "PROPN") or b.tag not in ("NOUN", "PROPN"):
                    counts["unsupported_nominal_category"] += 1
                if not first:
                    counts["native_object_before_subject"] += 1
                if last.form != "." or last.label != "punct" or last.head != verb.pos:
                    counts["not_standard_root_attached_terminal_period"] += 1
                if any(w.tag == "PUNCT" for w in tokens[:-1]):
                    counts["internal_sentence_punctuation"] += 1
                if scaffold + [last.pos] != [w.pos for w in tokens]:
                    counts["additional_tokens_or_wrong_order_relative_to_core"] += 1
                if scaffold != list(range(min(scaffold), max(scaffold) + 1)):
                    counts["noncontiguous_or_nonstandard_order_core_SVO"] += 1
                    bounds = set(range(min(scaffold), max(scaffold) + 1))
                    for pos in bounds - set(scaffold):
                        item = tokens[pos - 1]
                        flavor = "verb_dependent" if item.head == verb.pos else "nominal_dependent_or_other_attachment"
                        detail = audit.family(item.label)
                        counts[f"internal_gap_token/{flavor}/{detail}"] += 1
                    continue
                if not first or a.tag not in ("NOUN", "PROPN") or b.tag not in ("NOUN", "PROPN"):
                    continue
                outside = {w.pos for w in tokens} - set(scaffold)
                # Count attachment of each entire excluded component, without looking at lexical identity.
                external_roots = [tokens[i - 1] for i in sorted(outside) if tokens[i - 1].head not in outside]
                for top in external_roots:
                    target = "verb" if top.head == verb.pos else "nominal_role" if top.head in sa | sb else "other"
                    section = "prefix" if top.pos < min(scaffold) else "suffix"
                    counts[f"outside_attachment/{section}/{target}/{top.label}"] += 1
                if (external_roots and any(w.tag not in ("PUNCT", "SYM") for w in external_roots)
                        and all(audit.family(w.label) == "punct" or (w.head == verb.pos and audit.family(w.label) in allowed_ancillary)
                                for w in external_roots)):
                    counts["contiguous_under_punctuation_flexible_attachment"] += 1
                if all(w.tag == "PUNCT" and audit.family(w.label) == "punct" for w in external_roots):
                    counts["all_outside_words_are_punctuation"] += 1
                if not external_roots or any(w.head != verb.pos or audit.family(w.label) not in allowed_ancillary
                                             for w in external_roots):
                    counts["contiguous_but_extra_material_not_wholly_root_attached_ancillary"] += 1
                    continue
                counts["contiguous_with_only_root_attached_ancillary_or_outer_punctuation"] += 1
                if any(audit.family(w.label) != "punct" for w in external_roots):
                    counts["qualifying_material_has_root_ancillary_phrase"] += 1
                if all(audit.family(w.label) == "punct" for w in external_roots):
                    counts["qualifying_material_only_outer_punctuation"] += 1
    if counts["eligible_before_whole_sentence_layout"] != 6:
        raise ArithmeticError("readback did not reproduce the six implicated active layouts")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    ns = parser.parse_args()
    with ns.out.open("x") as out:
        out.write(json.dumps(describe(ns.source), sort_keys=True, indent=2) + "\n")
