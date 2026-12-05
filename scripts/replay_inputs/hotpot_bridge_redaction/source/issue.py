"""Prepare reproducible, separately sealed blind and owner HotpotQA inputs."""

from collections import Counter
from hashlib import sha256
import hmac
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cohort
from native_contract import canon, owner_dir, require, write_once
from panel_exposure import exact_rendered_sentence_matches, exact_source_matches, read_fit_windows
import reduce
import render
from tag_hotpot_evidence import _joined_document, _visible_support
from worker import WIRE_STUDY
from grade import OWNER_STUDY

PREFLIGHT = "kam-hotpot-bridge-redaction-natural-mix-preflight-v1"
RELEASE = "kam-hotpot-bridge-redaction-natural-mix-release-v1"


def digest(value):
    return sha256(canon(value)).hexdigest()


def commit(secret, domain, source):
    return hmac.new(secret, b"kam-hotpot-bridge-redaction:"+domain.encode()+b":"+canon(source), sha256).hexdigest()


def training_exposure(candidates, rendered, tokenizer, fit_api, model_root, work_root, fit_authority):
    rows = [(dict(context=candidate.context, question=candidate.case["question"]), candidate.case["titles"])
            for candidate in candidates]
    normal, normal_receipt = exact_source_matches(model_root/"corpus", rows)
    streams, plans, width, fit_receipt = read_fit_windows(fit_api, model_root, work_root, fit_authority)
    snippets = {}
    for i, (_, documents, _) in rendered.items():
        row = candidates[i]
        visible = {}
        for role, title in zip(("earlier", "gold"), row.case["titles"][:2], strict=True):
            _, bounds = _joined_document(title, row.context[title])
            selected = sorted({position for name, position in row.facts if name == title})
            spans, coverage = _visible_support(documents[role], [bounds[position] for position in selected])
            require(coverage["full"] == len(selected) == len(spans), "native author span changed before training audit")
            for j, (begin, end) in enumerate(spans):
                visible[f"{role}_{j}"] = documents[role].text[begin:end]
        visible["foil"] = documents["foil"].text
        snippets[i] = {"visible": visible}
    token_hits, token_receipt = exact_rendered_sentence_matches(tokenizer, snippets, streams, plans, width)
    hits = {index for index, *_ in normal} | {index for index, *_ in token_hits}
    return hits, {"exact_full_text": normal_receipt, "exact_native_token_sequences": token_receipt,
                  "fit_schedule": fit_receipt, "full_text_hit_count": len(normal),
                  "token_sequence_hit_count": len(token_hits), "rows_with_either_hit": len(hits)}


def assemble(candidates, historical, tokenizer, literal, exposure, *, authority, protocol, source_plan, secret, history_ready):
    require(type(secret) is bytes and len(secret) == 32, "source key must be exactly 32 owner bytes")
    graph, history_hits = cohort.components(candidates, historical)
    rendered = {}
    for i, item in enumerate(candidates):
        pair = cohort.native_pair(tokenizer, item, literal)
        if pair is not None:
            rendered[i] = pair
    training_hits, fit_audit = exposure(candidates, rendered)
    require(training_hits <= set(range(len(candidates))), "training audit referred outside the frozen candidate universe")
    enrolled, graph_audit = cohort.select(candidates, graph, history_hits, training_hits, rendered)
    # Freeze this order and denominator before trying any of the redaction eligibility rules.
    panel = [(candidates[i].case["id"], candidates[i].case["cohort"], rendered[i][0]) for i in enrolled]
    roster_pin = commit(secret, "parent", panel)
    rows, owner, accepted, geometry, attrition = [], [], [], [], Counter()
    for i in enrolled:
        item = candidates[i]
        archived, _, _ = rendered[i]
        try:
            worker, keys, audit = render.blind_rows(tokenizer, item.case, item.context, item.facts, archived, secret)
        except render.SourceIneligible as problem:
            attrition[item.case["cohort"], str(problem)] += 1
            continue
        rows.extend(worker)
        owner.extend(keys)
        accepted.append((item.case["id"], item.case["cohort"]))
        geometry.append(audit)
    kept = Counter(category for _, category in accepted)
    passed = len(accepted) >= cohort.MINIMUM and all(kept[category] for category in cohort.COHORTS)
    release_eligible = bool(passed and history_ready)
    source = {"study": PREFLIGHT, "protocol_sha256": protocol, "source_plan_sha256": source_plan,
              "historical_authority_sha256": authority, "native_candidate_rows": len(candidates),
              "native_rendered_rows": len(rendered), "components": len(graph), "component_filter": graph_audit,
              "eligibility": {"parent_by_native_link": dict(Counter(category for _, category, _ in panel)),
                              "redaction_eligible_by_native_link": dict(kept),
                              "redaction_reject_by_native_link": {
                                  category: {why: count for (group, why), count in sorted(attrition.items()) if group == category}
                                  for category in cohort.COHORTS}},
              "decisions": {"balanced_96_per_cohort_attempted": False, "redaction_geometry_passed": bool(passed),
                            "historical_authority_complete": history_ready, "redaction_source_passed": release_eligible,
                            "scoring_launched": False}, "fit_exposure": fit_audit,
              "parent_roster_hmac": roster_pin, "eligible_hmac": commit(secret, "eligible", accepted),
              "geometry_counts": {"tokens_redacted": dict(Counter(x["tokens_redacted"] for x in geometry)),
                                  "sham_distance": dict(Counter(x["sham_distance"] for x in geometry))}}
    if not release_eligible:
        return source, None
    source_pin = digest(source)
    wire = {"study": WIRE_STUDY, "protocol_sha256": protocol, "source_lock_sha256": source_pin,
            "option_tokens": list(render.OPTION), "rows": sorted(rows, key=lambda row: row["id"])}
    owner_doc = {"study": OWNER_STUDY, "protocol_sha256": protocol, "wire_sha256": digest(wire),
                 "source_lock_sha256": source_pin, "rows": sorted(owner, key=lambda row: row["id"])}
    tokens = {row["id"]: row["input_ids"] for row in rows}
    reduce.audit_wire(reduce.orient(owner_doc["rows"]), tokens, render.MASK)
    return source, (wire, owner_doc)


def publish(args, source, issued):
    owner_dir(args.out)
    if args.mode == "preflight":
        require(not args.preflight_sha256, "preflight cannot reuse an outcome lock")
        write_once(args.out/"source-preflight.safe.json", source)
        return digest(source)
    require(issued is not None and args.preflight_sha256 == digest(source),
            "release requires a reproduced passing source preflight")
    wire, owner = issued
    final = args.out/"hotpot-bridge-source-release"
    require(not os.path.lexists(final), "source release output already exists")
    with TemporaryDirectory(prefix=".bridge-source-", dir=args.out) as scratch:
        ready = Path(scratch)/"ready"
        (ready/"worker").mkdir(mode=0o700, parents=True)
        (ready/"owner").mkdir(mode=0o700)
        ready.chmod(0o700)
        write_once(ready/"worker"/"wire.private.json", wire)
        write_once(ready/"owner"/"orientation.private.json", owner)
        release = {"study": RELEASE, "source_lock_sha256": digest(source), "wire_sha256": digest(wire),
                   "owner_sha256": digest(owner), "native_forwards": 0,
                   "families_by_native_link": source["eligibility"]["redaction_eligible_by_native_link"]}
        write_once(ready/"source-release.safe.json", release)
        require(not os.path.lexists(final), "source release appeared during compilation")
        ready.rename(final)
    return digest(release)
