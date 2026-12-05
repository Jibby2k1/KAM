"""Score-free connected source selection for the natural-mix HotpotQA role."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata

from tag_hotpot_evidence import ROLES, _decode_document, _render, tag_hotpot_evidence


ROLE = "kam-hotpot-bridge-redaction-natural-mix-v1"
COHORTS = ("linked", "unlinked")
MAXIMUM = 192
MINIMUM = 48


def words(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def titles(text):
    title = words(text.replace("_", " "))
    stem = re.sub(r"\s*\([^()]+\)\s*$", "", text).strip()
    return {title, words(stem.replace("_", " "))} - {""}


def token(key, text):
    return sha256(f"{ROLE}:{key}:{text}".encode()).hexdigest()


def keys_for(identifier, question, passages):
    """Project an authenticated question and actually displayed source articles."""
    keys = set()
    if identifier is not None:
        keys.add(token("id", identifier))
    if question is not None and words(question):
        keys.add(token("question", words(question)))
    for title, sentences in passages:
        sentence_words = tuple(words(sentence) for sentence in sentences)
        body = " ".join(filter(None, sentence_words))
        keys.update(token("title", value) for value in titles(title))
        if body:
            keys.add(token("body", body))
            keys.add(token("display", words(title + " " + body)))
        keys.update(token("sentence", sentence) for sentence in sentence_words if len(sentence.split()) >= 8)
    return keys


@dataclass(frozen=True, repr=False)
class Candidate:
    case: dict
    context: dict
    facts: tuple
    keys: frozenset
    priority: str

    @classmethod
    def from_publisher(cls, row, frozen_choice):
        first, gold, foil, cohort = frozen_choice
        ordered = (first, gold, foil)
        context = dict(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
        if len(context) != len(row["context"]["title"]):
            raise ValueError("duplicate publisher context title")
        facts = tuple(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True))
        identifier = row["id"]
        case = {"id": identifier, "question": row["question"], "answer": row["answer"].strip(),
                "titles": list(ordered), "cohort": cohort,
                "passages": [title+". "+" ".join(context[title]) for title in ordered]}
        identity = keys_for(identifier, row["question"], ((title, context[title]) for title in ordered))
        return cls(case, context, facts, frozenset(identity), token("rank", identifier))


class Closure:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, node):
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def join(self, first, second):
        a, b = self.root(first), self.root(second)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def components(candidates, historical):
    """Build full candidate closure before admission, including excluded connectors."""
    if len({candidate.case["id"] for candidate in candidates}) != len(candidates):
        raise ValueError("repeated publisher candidate identity")
    graph, seen = Closure(len(candidates)), {}
    for i, candidate in enumerate(candidates):
        for key in sorted(candidate.keys):
            graph.join(i, seen.setdefault(key, i))
    by_component = {}
    for i in range(len(candidates)):
        by_component.setdefault(graph.root(i), []).append(i)
    history_hits = {graph.root(i) for i, row in enumerate(candidates) if row.keys & historical}
    return by_component, history_hits


def native_pair(tokenizer, candidate, literal):
    """Rebuild both stock prompts without putting a redaction into eligibility."""
    case = candidate.case
    documents = {role: _decode_document(tokenizer, source)
                 for role, source in zip(ROLES, case["passages"], strict=True)}
    earlier, gold, foil = (documents[role].text for role in ROLES)
    if not literal(case["titles"][1], earlier) or not literal(case["answer"], gold) or literal(case["answer"], foil):
        return None
    foil_title = case["titles"][2]
    foil_visible = len(words(foil_title).split()) >= 2 and literal(foil_title, earlier)
    if (case["cohort"] == "linked") != foil_visible:
        return None
    archived = []
    for option in (0, 1):
        body, _ = _render(case, documents, option)
        wrap = tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                             add_generation_prompt=True)
        tokens = tokenizer.encode(wrap, add_special_tokens=False)
        archived.append({"id": case["id"], "cohort": case["cohort"], "expected": option, "ids": tokens})
    tags = tag_hotpot_evidence(tokenizer, case=case, context=candidate.context, supporting_facts=candidate.facts,
                               archived_presentations=archived)
    for index, role in enumerate(("earlier", "gold")):
        source_count = len({sentence for title, sentence in candidate.facts if title == case["titles"][index]})
        for view in tags:
            coverage = getattr(view, role+"_coverage")
            if coverage.fully_visible_sentences != source_count or not coverage.admitted_tokens:
                return None
    if archived[0]["ids"] == archived[1]["ids"]:
        return None
    return archived, documents, tags


def select(candidates, graph, history_hits, training_hits, rendered):
    """One representative per whole clean component, independent of redaction."""
    training_components = {root for root, indexes in graph.items() if training_hits.intersection(indexes)}
    nominated, audit = [], Counter()
    for root, indices in graph.items():
        if root in history_hits:
            audit["reserved_components"] += 1
            continue
        if root in training_components:
            audit["training_overlap_components"] += 1
            continue
        eligible = [index for index in indices if index in rendered]
        if not eligible:
            audit["no_rendered_member_components"] += 1
            continue
        reserve = min(eligible, key=lambda i: (candidates[i].priority, candidates[i].case["id"]))
        nominated.append(reserve)
    ordered = sorted(nominated, key=lambda i: (candidates[i].priority, candidates[i].case["id"]))
    audit["admitted_components_before_cap"] = len(ordered)
    return ordered[:MAXIMUM], dict(audit)
