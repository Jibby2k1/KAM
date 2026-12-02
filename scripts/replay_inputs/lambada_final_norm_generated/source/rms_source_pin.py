"""Verify immutable stock RMSNorm source without Python-version AST display defaults."""
import ast
from hashlib import sha256
import json
from platform import python_version


STABLE_KEYS = ("module_source_sha256", "forward_source_sha256", "forward_explicit_fields_sha256")


def sha(data):
    return sha256(data).hexdigest()


def explicit_fields(node):
    if isinstance(node, ast.AST):
        return [type(node).__name__, [[k, explicit_fields(v)] for k, v in ast.iter_fields(node)]]
    if isinstance(node, list):
        return [explicit_fields(v) for v in node]
    return node


def stable_source_fingerprints(raw):
    module = ast.parse(raw)
    klass, = [n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "LlamaRMSNorm"]
    forward, = [n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "forward"]
    body = ast.Module(body=forward.body, type_ignores=[])
    return {
        "module_source_sha256": sha(raw),
        "forward_source_sha256": sha(ast.get_source_segment(raw.decode(), forward).encode()),
        "forward_explicit_fields_sha256": sha(json.dumps(explicit_fields(body), separators=(",", ":")).encode()),
        "legacy_ast_dump_sha256": sha(ast.dump(body, include_attributes=False).encode()),
        "python": python_version(),
    }


def source_audit(path, pin):
    raw = path.read_bytes()
    if sha(raw) != pin["module_source_sha256"]:
        raise ValueError("Pinned complete Llama RMSNorm module bytes changed")
    actual = stable_source_fingerprints(raw)
    if any(actual[k] != pin[k] for k in STABLE_KEYS):
        raise ValueError("Pinned exact RMSNorm forward source or explicit AST fields changed")
    return actual
