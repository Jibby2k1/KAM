"""Export only ordinal support maps and opaque report components from owner FinQA training."""

from argparse import ArgumentParser
from hashlib import sha256
import hmac
import os
from pathlib import Path
from tempfile import mkdtemp
import shutil

from e424_io import Stop, digest, encode, fresh_owner, lines, need, pin, read_bytes, stable_json, write_new


OWNER_PIN = "570a1776d484138ecbe15f2635eadc11184f254a106931eefac8f1269767b4c3"
LABEL_STUDY = "kam-finqa-opaque-training-labels-e424-v1"
ROLES = {"fit": (3021, 433), "tuning": (449, 78)}
EXCLUSIONS = {"excluded-dev-overlap", "excluded-malformed-support", "excluded-dev-and-malformed-support"}
LEDGER_FIELDS = {"source_ordinal", "author_id", "company", "report", "page", "pool_sha256",
                 "normalized_pool_sha256", "normalized_question_sha256", "assignment",
                 "role_ordinal", "component_sha256"}


def assemble(ledger, supports, salt, source, source_pin=OWNER_PIN, expected_roles=ROLES):
    need(type(salt) is bytes and len(salt) == 32, "owner-component-salt")
    components = {role: [] for role in expected_roles}
    group_roles = {}
    for ordinal, row in enumerate(ledger):
        need(type(row) is dict and set(row) == LEDGER_FIELDS and type(row["source_ordinal"]) is int
             and row["source_ordinal"] == ordinal and pin(row["component_sha256"]), "owner-train-ledger-geometry")
        role, component = row["assignment"], row["component_sha256"]
        need(group_roles.setdefault(component, role) == role, "owner-group-crossed-role")
        if role in expected_roles:
            need(type(row["role_ordinal"]) is int and row["role_ordinal"] == len(components[role]),
                 "owner-role-ordinal")
            alias = hmac.new(salt, b"e424-finqa-component\0" + bytes.fromhex(component), sha256).hexdigest()
            components[role].append(alias)
        else:
            need(role in EXCLUSIONS and row["role_ordinal"] is None, "owner-exclusion-ordinal")

    output = {}
    for role, (n, groups) in expected_roles.items():
        need(len(components[role]) == n and len(set(components[role])) == groups
             and len(supports[role]) == n, "owner-role-census")
        rows = []
        for ordinal, (item, component) in enumerate(zip(supports[role], components[role], strict=True)):
            need(type(item) is dict and set(item) == {"ordinal", "support_ordinals"}
                 and type(item["ordinal"]) is int and item["ordinal"] == ordinal, "owner-support-binding")
            indices = item["support_ordinals"]
            need(type(indices) is list and indices and all(type(i) is int and i >= 0 for i in indices)
                 and indices == sorted(set(indices)), "owner-support-order")
            rows.append(encode({"ordinal": ordinal, "component": component, "support_ordinals": indices}))
        data = b"".join(rows)
        receipt = {
            "study": LABEL_STUDY, "role": role, "source_safe_sha256": source_pin,
            "blind_input_sha256": source["artifacts"][f"{role}-blind-wire.jsonl"],
            "upstream_support_sha256": source["artifacts"][f"{role}-support-key.jsonl"],
            "labels_sha256": digest(data), "questions": n, "components": groups,
            "safe_support_ordinals_only": True, "author_id_or_execution_answer_exported": False,
        }
        output[role] = data, encode(receipt)
    return output


def export(owner, output):
    source = stable_json(read_bytes(owner / "source.safe.json", OWNER_PIN, 65536))
    need(source["status"] == "train_roles_verified_after_whole_component_quarantine"
         and source["dev_gold_or_intervention_opened"] is False and source["native_predictions_opened"] is False
         and source["census"]["training_every_source_ordinal_in_private_ledger"] == 6251, "owner-train-repair-scope")
    root = owner / "owner-private"
    files = source["artifacts"]
    ledger = lines(read_bytes(root / "owner-train-group-index.jsonl", files["owner-train-group-index.jsonl"],
                              6 * 1024**2), 6251)
    supports = {}
    for role, (n, groups) in ROLES.items():
        scope = source["census"]["role_counts"][role]
        need((scope["questions"], scope["components"]) == (n, groups), "owner-scope-counts")
        name = f"{role}-support-key.jsonl"
        supports[role] = lines(read_bytes(root / name, files[name], 2 * 1024**2), n)
    salt = os.urandom(32)
    products = assemble(ledger, supports, salt, source)
    need(output.is_absolute() and output.parent.resolve() == output.parent and output.parent.is_dir()
         and not output.exists() and not output.is_symlink(), "fresh-owner-label-projection")
    temporary = Path(mkdtemp(prefix=".finqa-e424-labels-", dir=output.parent))
    try:
        write_new(temporary / "component-salt.owner-private", salt)
        pins = {}
        for role, (labels, receipt) in products.items():
            fresh_owner(temporary / role)
            write_new(temporary / role / "role-labels.private.jsonl", labels)
            pins[role] = write_new(temporary / role / "owner-labels.safe.json", receipt)
        need(not output.exists() and not output.is_symlink(), "fresh-owner-label-projection")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return pins


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--owner-train-projection", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    try:
        result = export(args.owner_train_projection, args.output)
    except (Stop, OSError, KeyError, ValueError, TypeError):
        raise SystemExit("e424-owner-label-export-stopped") from None
    print(encode({"owner_label_receipt_sha256": result}).decode(), end="")


if __name__ == "__main__":
    main()
