#!/usr/bin/env python3
"""Lock independent MuSiQue bridge placements with preserved tokens and mirrored labels."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_kam_natural_data import stable, words
from kam_adapter_preservation import LLAMA_ID, MODEL_REGISTRY, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import doc_keys, read
from prepare_kam_long_sparse import display, load_locked_tokenizer, tokenize_retrieval
from prepare_kam_musique_endpoint_pairs import candidate, literal
from prepare_kam_musique_lexical_challenge import paragraph, question_key, read_member, visible
from prepare_kam_native_musique import MEMBERS
from prepare_kam_natural_router import title_key
from prepare_kam_route_position_training import reorder, training_span

PROTOCOL = "kam-ld04-native-flash-placement-v1"
WIDTH = 8192
BLOCK = 64
TARGET_PER_STRATUM = 48
MINIMUM_PER_STRATUM = 32
PLACEMENTS = {"far": (6, 14), "middle": (57, 67), "near": (103, 109)}
QID = re.compile(r"[234]hop__\d+(?:_\d+)+")
SOURCES = (
    "scripts/prepare_kam_native_flash_placement.py", "scripts/eval_kam_native_flash_placement.py",
    "scripts/kam_adapter_preservation.py", "scripts/prepare_kam_long_sparse.py",
    "scripts/prepare_kam_musique_endpoint_pairs.py", "scripts/prepare_kam_route_position_training.py",
    "scripts/prepare_kam_musique_lexical_challenge.py", "slurm/native_flash_placement.sbatch",
)
ROOT = Path(__file__).resolve().parent.parent
DOC_ID_FIELDS = {
    "foil_id", "support_ids", "premise_source_ids", "filler_ids",
    "evidence_title_sha256", "premise_title_sha256", "support_title_sha256",
    "foil_title_sha256", "document_key_hashes",
}


def visit_doc_ids(item, blocked):
    if isinstance(item, dict):
        for key, value in item.items():
            if key in DOC_ID_FIELDS:
                items = value if isinstance(value, list) else (value,)
                blocked.update(x for x in items if isinstance(x, str) and len(x) == 64)
            if key == "title" and isinstance(value, str):
                blocked.add(stable(title_key(value)))
            visit_doc_ids(value, blocked)
    elif isinstance(item, list):
        for value in item:
            visit_doc_ids(value, blocked)


def reservations(paths):
    ids, blocked, fingerprints = set(), set(), {}
    for path in paths:
        sig = digest(path)
        if sig in fingerprints:
            continue
        raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        text = raw.decode()
        seen = set(QID.findall(text))
        before = len(blocked)
        visit_doc_ids(json.loads(text), blocked)
        ids |= seen
        fingerprints[sig] = {"entry_name": path.name, "musique_question_ids": len(seen),
                             "new_document_or_title_pins": len(blocked)-before}
    return ids, blocked, fingerprints


def publisher_dev(source, authority):
    data = sha256()
    entries = []
    assert digest(source) == authority["archive_sha256"]
    with ZipFile(source) as archive, archive.open(MEMBERS["dev"]) as raw:
        for line in raw:
            data.update(line)
            if line.strip():
                entries.append(json.loads(line))
    assert data.hexdigest() == authority["member_sha256"]["dev"]
    return entries


def allowed(doc, blocked):
    for key in doc_keys(doc):
        if key in blocked or stable(key) in blocked:
            return False
    return True


def sites(qid):
    return {name: BLOCK*(lo+int(stable(f"{PROTOCOL}:{name}:{qid}")[:12],16) % (hi-lo+1))
            for name,(lo,hi) in PLACEMENTS.items()}


def place(tokenizer, raw, pair):
    positions = sites(raw["id"])
    start, stop = training_span(tokenizer,raw,pair,width=WIDTH,max_shift=max(positions.values()))["span"]
    answer, details = {}, {}
    for label, position in positions.items():
        shift = position-start
        end = position+stop-start
        assert shift > 0 and end < WIDTH
        output = []
        for row in pair:
            initial = row["ids"]
            moved = reorder(initial,(start,stop),shift)
            assert len(moved) == len(initial) == WIDTH and Counter(moved) == Counter(initial)
            assert moved[:start] == initial[:start] and moved[end:] == initial[end:]
            assert moved[position:end] == initial[start:stop]
            assert moved[start:position] == initial[stop:end]
            output.append(row | {"ids": moved})
        answer[label] = output
        details[label] = [position,end]
    assert len({tuple(v) for v in details.values()}) == len(PLACEMENTS)
    assert all(item[0]["ids"][:max(hi for _,hi in details.values())] ==
               item[1]["ids"][:max(hi for _,hi in details.values())] for item in answer.values())
    return answer, details


def select(tokenizer, train, dev, reserved, blocked, *, linked_first=False):
    excluded_words = set()
    initial_blocked = len(blocked)
    for row in (*train,*dev):
        if row["id"] in reserved:
            excluded_words.add(question_key(row["question"]))
            for p in row["paragraphs"]:
                if p["is_supporting"]:
                    blocked.update(doc_keys(paragraph(p)))
    cases = []
    for row in train:
        if row["id"] not in reserved and question_key(row["question"]) not in excluded_words and row["answerable"]:
            cases.append(row)
    cases.sort(key=lambda row: stable(f"{PROTOCOL}:select:{row['id']}"))

    fillers, filler_titles = [], set()
    for row in cases:
        for raw in row["paragraphs"]:
            if raw["is_supporting"]:
                continue
            doc = paragraph(raw)
            title = title_key(doc["title"])
            if title not in filler_titles and allowed(doc,blocked):
                filler_titles.add(title)
                fillers.append(doc)
        if len(fillers) >= 512:
            break
    assert len(fillers) >= 512

    counts, reject = Counter(), Counter()
    per_position = {name: [] for name in PLACEMENTS}
    used_ids, used_words, used_titles, used_families = set(),set(),set(),set()
    accepted = []
    for wanted in ((True,False) if linked_first else (None,)):
        for row in cases:
            if all(counts[str(link)] >= TARGET_PER_STRATUM for link in (False,True) if wanted is None or link == wanted):
                break
            if not row["id"].startswith("2hop__"):
                continue
            q = candidate(row)
            if q is None:
                reject["no_literal_two_hop_anchor_chain"] += 1
                continue
            got_word, family = question_key(q["question"]), stable(q["family"])
            if got_word in used_words or family in used_families:
                reject["within_panel_question_or_family"] += 1
                continue
            early, gold = q["evidence"]
            active_titles = {title_key(d["title"]) for d in q["evidence"]}
            if len(active_titles) != 2 or active_titles & used_titles or not all(allowed(d,blocked) for d in q["evidence"]):
                reject["reserved_or_repeated_support"] += 1
                continue
            e,g = (visible(tokenizer,d) for d in (early,gold))
            if not literal(q["anchor"],e) or not literal(q["anchor"],g) or not any(literal(x,g) for x in q["answers"]):
                reject["chain_truncation"] += 1
                continue
            terms = set(words(q["question"]))
            gold_overlap = len(terms & set(words(g)))
            choices = []
            for raw in row["paragraphs"]:
                if raw["is_supporting"]:
                    continue
                foil = paragraph(raw)
                title = title_key(foil["title"])
                if title in active_titles or title in used_titles or not allowed(foil,blocked):
                    continue
                if any(literal(x,display(foil)) for x in q["answers"]):
                    continue
                text = visible(tokenizer,foil)
                link = literal(q["anchor"],text)
                if (wanted is None or link == wanted) and counts[str(link)] < TARGET_PER_STRATUM:
                    gap = abs(len(terms & set(words(text))) - gold_overlap)
                    choices.append((gap,stable(f"{PROTOCOL}:foil:{foil['id']}"),link,foil))
            if not choices:
                reject["no_eligible_native_foil"] += 1
                continue
            lexical_gap, _, link, foil = min(choices,key=lambda x:x[:2])
            raw = {"id": q["id"], "family": family, "question": q["question"], "split": "train-evaluation-only",
                   "earlier": early, "gold": gold, "foil": foil, "anchor": q["anchor"], "answers": q["answers"],
                   "anchored_foil": link, "distractors": []}
            pair, meta = tokenize_retrieval(tokenizer,{"cases":[raw],"filler_bank":fillers},1,context=WIDTH)
            moved, details = place(tokenizer,raw,pair)
            assert [x["expected"] for x in pair] == [0,1]
            assert all(tuple(x["expected"] for x in y) == (0,1) for y in moved.values())
            for label in PLACEMENTS:
                per_position[label].extend(moved[label])
            case, = meta
            accepted.append(case | {"question_sha256":got_word,"new_source_title_hashes":
                                    [stable(title_key(d["title"])) for d in (early,gold,foil)],
                                    "lexical_overlap_gap":lexical_gap,"evidence_sites":details})
            used_ids.add(q["id"])
            used_words.add(got_word)
            used_families.add(family)
            used_titles |= active_titles | {title_key(foil["title"])}
            counts[str(link)] += 1
    assert used_ids.isdisjoint(reserved) and used_words.isdisjoint(excluded_words)
    assert len(accepted) == len(used_ids) == len(used_families) == len(used_words)
    assert len(used_titles) == 3*len(accepted)
    return per_position, accepted, {
        "counts_per_foil_linkage":dict(counts),"rejections_encountered":dict(reject),
        "reserved_qid_count":len(reserved),"reserved_normalized_question_count":len(excluded_words),
        "reserved_document_pins_initial":initial_blocked,"reserved_document_keys_after_id_lookup":len(blocked),
        "new_distinct_support_and_foil_title_count":len(used_titles),"fresh_filler_bank_count":len(fillers),
    }


def prepare(token_root, work, train_source, archive, authority, prior, linked_first, previous):
    p = read(authority)
    train = read_member(train_source,p["member_sha256"]["train"])
    dev = publisher_dev(archive,p)
    reserved, blocked, sources = reservations(prior)
    assert any(artifact["musique_question_ids"] for artifact in sources.values())
    assert any(artifact["new_document_or_title_pins"] for artifact in sources.values())
    tokenizer, tok_path = load_locked_tokenizer(token_root)
    prompts, holdout, eligibility = select(tokenizer,train,dev,reserved,blocked, linked_first=linked_first)
    count = eligibility["counts_per_foil_linkage"]
    passed = all(count.get(str(link),0) >= MINIMUM_PER_STRATUM for link in (False,True))
    plan = {
        "protocol": PROTOCOL, "sources": {name: digest(ROOT/name) for name in SOURCES},
        "selector": "linked-first" if linked_first else "mixed-greedy",
        "prior_feasibility_sha256": digest(previous) if previous else None,
        "publisher_authority_sha256": digest(authority), "publisher_archive_sha256": p["archive_sha256"],
        "publisher_training_member_sha256": p["member_sha256"]["train"],
        "publisher_development_member_sha256": p["member_sha256"]["dev"],
        "reserved_manifests": sources, "tokenizer_sha256": digest(tok_path),
        "llama_model":LLAMA_ID,"llama_revision":MODEL_REGISTRY[LLAMA_ID][0],
        "backend":"untouched Llama, native forced PyTorch Flash SDPA, no adapters",
        "width":WIDTH, "position_intervals_blocks":PLACEMENTS,
        "target_per_linkage":TARGET_PER_STRATUM,"minimum_per_linkage":MINIMUM_PER_STRATUM,
        "matched_inputs":"same width, evidence, filler order, token multiset and endpoint suffix per mirrored label",
        "tie_policy":"strict exact label in both orders, tie counts as missed",
        "primary":"both native Flash near-minus-middle and far-minus-middle strict mirrored accuracy",
        "primary_minimum_accuracy_delta": .05,
        "uncertainty":"paired family (one question per family) percentile 95% intervals fixed seed",
        "feasibility_passed":passed, **eligibility,
    }
    write_json(work/"feasibility.json",plan)
    if passed:
        panel = work/"inputs.json"
        write_json(panel,prompts)
        write_json(work/"manifest.json", plan | {"inputs_sha256": digest(panel),"questions": holdout})
    print(json.dumps(eligibility | {"feasibility_passed":passed},sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for value in ("token_root","work","train_source","publisher_archive","publisher_authority"):
        cli.add_argument(value,type=Path)
    cli.add_argument("--reserve",type=Path,action="append",required=True)
    cli.add_argument("--linked-first",action="store_true")
    cli.add_argument("--previous-feasibility",type=Path)
    args = cli.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    prepare(args.token_root,args.work,args.train_source,args.publisher_archive,args.publisher_authority,args.reserve,
            args.linked_first,args.previous_feasibility)
