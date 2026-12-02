"""Bounded JSON program adapter for the pinned FinQA author evaluator."""
from collections import Counter
from contextlib import redirect_stdout
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import importlib.util
from io import StringIO
import json
import math
from pathlib import Path
import re

AUTHOR_SHA = "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13"
ARITH = frozenset(("add", "subtract", "multiply", "divide", "exp", "greater"))
TABLE = frozenset(("table_max", "table_min", "table_sum", "table_average"))
CONSTANT = re.compile(r"const_(m1|[0-9]{1,8}(?:\.[0-9]{1,8})?)\Z")
REF = re.compile(r"#([0-7])\Z")
PLAIN = r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
NUMBER = re.compile(PLAIN + r"\Z")
VISIBLE = re.compile(r"(?<![\w.,])" + PLAIN + r"(?![\w,]|\.\d)")
STRUCTURAL = frozenset(map(Decimal, ("-1", "0", "1", "2", "10", "12", "100", "365", "1000", "1000000", "1000000000")))


def load_author(code):
    if sha256(code.read_bytes()).hexdigest() != AUTHOR_SHA:
        raise ValueError("FinQA author metric implementation hash differs")
    spec = importlib.util.spec_from_file_location("author_finqa_metric", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numeral(text):
    raw = text.replace("−", "-").replace(",", "")
    percent = raw.endswith("%")
    try:
        exact = Decimal(raw.removesuffix("%"))
    except InvalidOperation:
        return None
    return exact / 100 if percent else exact


def safe_plain(arg):
    return len(arg) <= 48 and bool(NUMBER.fullmatch(arg)) and numeral(arg) is not None


def parse_completion(text):
    if not isinstance(text, str) or len(text) > 4096:
        return "invalid", []
    try:
        structure = json.loads(text)
    except (ValueError, RecursionError):
        return "invalid", []
    if type(structure) is not list or len(structure) > 8:
        return "invalid", []
    if not structure:
        return "abstain", []
    decoded = []
    for step, item in enumerate(structure):
        if type(item) is not list or len(item) != 3 or not all(type(x) is str for x in item):
            return "invalid", []
        name, left, right = item
        if name in TABLE:
            if (right != "none" or not left or len(left) > 300 or left.strip() != left
                    or any(ch in left for ch in "|()\r\n\x00")):
                return "invalid", []
        elif name in ARITH:
            for arg in (left, right):
                ref = REF.fullmatch(arg)
                if not (safe_plain(arg) or CONSTANT.fullmatch(arg) or (ref and int(ref[1]) < step)):
                    return "invalid", []
        else:
            return "invalid", []
        decoded.append((name, left, right))
    return "program", decoded


def native_tokens(program):
    result = []
    for name, left, right in program:
        if name in ARITH:
            left = left.replace("−", "-")
            right = right.replace("−", "-")
        result.extend((name + "(", left, right, ")"))
    return result + ["EOF"]


def visible_evidence(question, chosen):
    texts = [question]
    tables = {}
    for c in chosen:
        if c["kind"] == "text":
            texts.append(c["text"])
        else:
            tables.setdefault(c["row_label"], []).append(c["cells"])
            texts.extend([c["row_label"], *c["columns"], *c["cells"]])
    values = {numeral(token.group()) for line in texts for token in VISIBLE.finditer(line)}
    return values, tables


def grounded(program, question, chosen, full_table):
    values, tables = visible_evidence(question, chosen)
    owner = {}
    for row in full_table:
        owner.setdefault(row[0], []).append(row[1:])
    for op, left, right in program:
        if op in TABLE:
            if len(tables.get(left, ())) != 1 or len(owner.get(left, ())) != 1 or tables[left] != owner[left]:
                return False
            continue
        for arg in (left, right):
            if REF.fullmatch(arg):
                continue
            const = CONSTANT.fullmatch(arg)
            if const:
                value = Decimal(-1 if const[1] == "m1" else const[1])
                if value not in STRUCTURAL:
                    return False
            elif numeral(arg) not in values:
                return False
    return True


def score_one(author, completion, answer, question, chosen):
    status, program = parse_completion(completion)
    result = {"status": status, "author_execution": False, "author_program": False,
              "author_symbolic_execution_mismatch": False, "visible_grounded": False,
              "author_executable": False, "grounded_execution": False}
    if status != "program":
        return result
    predicted = native_tokens(program)
    with redirect_stdout(StringIO()):
        flag, value = author.eval_program(predicted, answer["table"])
        symbolic = bool(author.equal_program(author.program_tokenization(answer["program"]), predicted))
    numeric = type(value) in (int, float)
    executable = bool(flag == 0 and (value in ("yes", "no") or (numeric and math.isfinite(value))))
    exec_match = executable and value == answer["exe_ans"]
    evidence = grounded(program, question, chosen, answer["table"])
    result.update(author_execution=exec_match, author_program=symbolic and exec_match,
                  author_symbolic_execution_mismatch=symbolic and not exec_match,
                  visible_grounded=evidence, grounded_execution=exec_match and evidence,
                  author_executable=executable)
    return result
