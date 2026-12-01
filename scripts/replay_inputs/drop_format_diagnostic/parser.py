"""Frozen numeric-only DROP formatting probes."""
from decimal import Decimal
import re

SCALAR=r"[+\-−]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
EXACT=re.compile(rf"\A(?:{SCALAR})\Z")
BOUNDED=re.compile(rf"(?<![\w.,+\-−])(?:{SCALAR})(?!\w|[.,][0-9]|[+\-−][0-9.])")
GUARDED=re.compile(r"[0-9](?:[/:][+\-−]?[0-9]|[\-−][0-9]|[eE][+\-−]?[0-9]|,[0-9]{1,2}(?![0-9,]))")
CATEGORIES=("empty","no_number","guarded_composite","exact_scalar","one_distinct_in_prose","multiple_distinct")


def normalize(value):
    return Decimal(value.replace(",", "").replace("−","-"))


def strict(value):
    x=value.strip()
    return normalize(x) if EXACT.fullmatch(x) else None


def visible_candidates(value):
    if GUARDED.search(value):
        return set()
    return {normalize(m.group()) for m in BOUNDED.finditer(value)}


def classify(value):
    exact=strict(value)
    if not value.strip():
        return "empty",None,None
    if exact is not None:
        return "exact_scalar",exact,exact
    if GUARDED.search(value):
        return "guarded_composite",None,None
    spans=visible_candidates(value)
    if len(spans)>1:
        return "multiple_distinct",None,None
    if spans:
        return "one_distinct_in_prose",None,spans.pop()
    return "no_number",None,None


def reference_set(qa):
    result=set()
    for row in [qa["answer"],*qa.get("validated_answers",[])]:
        if row.get("number"):
            assert isinstance(row["number"],str)
            val=strict(row["number"])
        elif len(row.get("spans",[]))==1:
            val=strict(row["spans"][0])
        else:
            val=None
        if val is not None:
            result.add(val)
    assert result
    return result


def fixture():
    cases=[
      ("",("empty",None,None)),("nothing",("no_number",None,None)),
      (" +1,234.50 ",("exact_scalar",Decimal("1234.5"),Decimal("1234.5"))),
      ("−.25",("exact_scalar",Decimal("-.25"),Decimal("-.25"))),
      ("The result is 42.",("one_distinct_in_prose",None,Decimal("42"))),
      ("7, and 7.00 again",("one_distinct_in_prose",None,Decimal("7"))),
      ("They had 12 then 3",("multiple_distinct",None,None)),
      ("It was 16%.",("one_distinct_in_prose",None,Decimal("16"))),
      ("1e3",("guarded_composite",None,None)),("2/2",("guarded_composite",None,None)),
      ("try 5-7",("guarded_composite",None,None)),
      ("bad group 12,34",("guarded_composite",None,None)),
      ("1,000 and 2,000",("multiple_distinct",None,None)),
      ("-14 to 14",("multiple_distinct",None,None)),
    ]
    assert all(classify(s)==want for s,want in cases)
    refs=reference_set({"answer":{"number":"-1"},"validated_answers":[{"spans":["1,000"]},{"spans":["5","6"]}]})
    assert refs=={Decimal("-1"),Decimal("1000")} and Decimal("1") not in refs
    return {"generated_cases":len(cases),"separate_denominator_and_sign":True,"model_or_sample_rows":0}
