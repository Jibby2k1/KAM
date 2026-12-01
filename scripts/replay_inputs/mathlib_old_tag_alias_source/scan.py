"""Conservative census of explicit same-module deprecation aliases."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

NAME = r'(?:[^\W\d]|_)[\w\d\'₀-₉]*(?:\.(?:[^\W\d]|_)[\w\d\'₀-₉]*)*'
ALIAS = re.compile(rf'^@\[deprecated\b(?P<metadata>.*?)\]\s+(?:protected\s+)?alias\s+'
                   rf'(?P<old>{NAME})\s*:=\s*(?P<new>{NAME})\s*$')
ATTRIBUTE_ONLY = re.compile(r'^(?:\s*)@\[deprecated\b[^\]]*\]\s*$')
ALIAS_ONLY = re.compile(r'^(?:protected\s+)?alias\s+')
SCOPE = re.compile(rf'^(namespace|(?:noncomputable\s+)?section|end)(?:\s+({NAME}))?\s*$')


def scrub(source):
    """Remove line and nested block comments, retaining strings and line breaks."""
    out = []
    depth, string, escaped = 0, False, False
    i = 0
    while i < len(source):
        char, pair = source[i], source[i:i + 2]
        if depth and pair in {"/-", "-/"}:
            depth += 1 if pair == "/-" else -1
            i += 2
            continue
        if depth:
            if char == "\n":
                out.append(char)
        elif string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                string = False
        elif pair == "/-":
            out.append(" ")
            depth = 1
            i += 2
            continue
        elif pair == "--":
            newline = source.find("\n", i)
            i = len(source) if newline < 0 else newline
            continue
        else:
            out.append(char)
            if char == '"':
                string = True
        i += 1
    if depth:
        raise ValueError("unbalanced block comment")
    return "".join(out)


def scan(source):
    aliases, namespaces = set(), []
    coverage = Counter()
    pending_attribute = None
    for line in scrub(source).splitlines():
        if not line.strip():
            continue
        # Local tactics/terms may contain the same keywords.
        if line[0].isspace():
            pending_attribute = None
            continue
        line = line.strip()
        scope = SCOPE.fullmatch(line)
        if scope:
            kind, name = scope.groups()
            if kind == "end":
                if not namespaces:
                    coverage["unresolved_namespace_end"] += 1
                else:
                    _, expected = namespaces.pop()
                    if name and name != expected:
                        coverage["unresolved_namespace_end"] += 1
            else:
                namespaces.append((kind, name))
            pending_attribute = None
            continue
        if ATTRIBUTE_ONLY.fullmatch(line):
            coverage["attribute_lines"] += 1
            pending_attribute = line
            continue
        candidate = line
        if pending_attribute is not None and ALIAS_ONLY.match(line):
            candidate = pending_attribute + " " + line
        elif line.startswith("@[deprecated"):
            coverage["attribute_lines"] += 1
        pending_attribute = None
        match = ALIAS.fullmatch(candidate)
        if not match:
            continue
        old, new = match["old"], match["new"]
        prefix = ".".join(name for kind, name in namespaces if kind == "namespace")
        if old.startswith("_root_."):
            old_id = old.removeprefix("_root_.")
        elif prefix:
            old_id = f"{prefix}.{old}"
        else:
            old_id = old
        aliases.add((old_id, prefix, new, " ".join(match["metadata"].split())))
        coverage["recognized_alias_lines"] += 1
    coverage["unclosed_scopes"] = len(namespaces)
    if coverage["unresolved_namespace_end"] or coverage["unclosed_scopes"]:
        raise ValueError(f"unresolved lexical scopes: {coverage}")
    return aliases, dict(coverage)


def endpoints(alias):
    old, prefix, new, _ = alias
    if new.startswith("_root_."):
        resolved = new.removeprefix("_root_.")
        return {old, resolved}
    # Include raw and namespace-prefixed spellings for conservative control disjointness.
    return {old, new, f"{prefix}.{new}" if prefix else new}


def maximum_pairs(changes, controls):
    """Exact order-independent disjoint change/control pair count."""
    rows = [(role, endpoints(row)) for role, items in enumerate((changes, controls)) for row in items]
    # Resolved endpoint disjointness only matters for the selected set. Branch on the smaller role.
    roles = [[end for kind, end in rows if kind == role] for role in (0, 1)]
    roles.sort(key=len)
    for size in range(len(roles[0]), 0, -1):
        if has_disjoint(roles[0], roles[1], size, size, frozenset()):
            return size
    return 0


def has_disjoint(first, second, first_count, second_count, used):
    if not first_count:
        if not second_count:
            return True
        first, second, first_count, second_count = second, (), second_count, 0
    if len(first) < first_count:
        return False
    return any(
        not (item & used)
        and has_disjoint(first[i + 1:], second, first_count - 1, second_count, used | item)
        for i, item in enumerate(first)
    )


def fixtures():
    source = r"""
namespace A.B
/- exclude /- nested -/ @[deprecated (since := "now")] alias hidden := current -/
@[deprecated (since := "then")] alias old := current
@[deprecated current (since := "then")]
alias older := current -- ignore this
noncomputable section
@[deprecated (since := "then")] alias _root_.outside := _root_.current
end
end A.B
"""
    rows, counts = scan(source)
    assert {row[0] for row in rows} == {"A.B.old", "A.B.older", "outside"}
    assert counts["recognized_alias_lines"] == 3
    row = lambda a, b: (a, "", b, "")
    assert maximum_pairs([row("a", "b"), row("c", "d")],
                         [row("e", "f"), row("b", "k")]) == 1
    assert maximum_pairs([row("a", "b"), row("c", "d")],
                         [row("e", "f"), row("g", "h")]) == 2


def main(root, repo, out):
    fixtures()
    protocol = json.loads((root / "tag-order-protocol.json").read_text())
    http = {(row["tag"], row["file"]): row for row in
            json.loads((root / "tag-order-http.json").read_text())}
    blocks = []
    match_local = 0
    for block in protocol["source_plan"]:
        changes, controls, files = [], [], []
        for file in block["files"]:
            parsed = []
            for tag in (block["from_tag"], block["to_tag"]):
                receipt = dict(http[tag, file])
                if receipt["http"] != "200" or receipt["status"]:
                    parsed.append(None)
                else:
                    body = (root / "source_bodies" / (tag + "_" + file.replace("/", "__"))).read_bytes()
                    if len(body) != receipt["bytes"] or len(body) > protocol["requests"]["maximum_bytes_per_file"]:
                        raise ValueError("source byte boundary changed")
                    aliases, coverage = scan(body.decode("utf-8"))
                    parsed.append(aliases)
                    receipt |= {"sha256": sha256(body).hexdigest(),
                                "aliases": len(aliases), "coverage": coverage}
                    if tag == "v4.23.0":
                        assert (repo / file).read_bytes() == body
                        match_local += 1
                files.append(receipt)
            if None not in parsed:
                older, newer = parsed
                # Compare <old spelling, scope, RHS spelling>; a changed attribute date alone is stable.
                older, newer = ({alias[:3] + ("",) for alias in setting} for setting in (older, newer))
                before_ids = {alias[0] for alias in older}
                after_ids = {alias[0] for alias in newer}
                removed = {alias for alias in older - newer if alias[0] not in after_ids}
                added = {alias for alias in newer - older if alias[0] not in before_ids}
                shared = older & newer
                changes.extend(removed | added)
                controls.extend(shared)
                files[-1] |= {"added_names": len(added), "removed_names": len(removed),
                              "stable_aliases": len(shared), "changed_rhs_same_name": len(older - newer - removed),
                              "exact_disjoint_pairs_within_path": maximum_pairs(removed | added, shared)}
        blocks.append({"from_tag": block["from_tag"], "to_tag": block["to_tag"],
                       "files": files, "source_changes": len(changes),
                       "source_controls": len(controls),
                       "pair_upper_bound_allowing_cross_path_role_match": maximum_pairs(changes, controls),
                       "qualifies": any(r.get("exact_disjoint_pairs_within_path", 0) >= 2 for r in files)})
    # Primary requires matched pairs in the same path and mutually disjoint endpoints across the two paths.
    for block in blocks:
        upper = block["pair_upper_bound_allowing_cross_path_role_match"]
        actual_lower = max(r.get("exact_disjoint_pairs_within_path", 0) for r in block["files"])
        block["qualification_determined"] = actual_lower >= 2 or upper < 2
    result = {"protocol_sha256": sha256((root / "tag-order-protocol.json").read_bytes()).hexdigest(),
              "refs_sha256": sha256((root / "refs.jsonl").read_bytes()).hexdigest(),
              "fixed_tag_files_matched_local": match_local, "blocks": blocks}
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
