"""Generated independent parsing, date/paragraph/citation and matching tests."""
from itertools import combinations
from random import Random

import networkx as nx

from census_e370 import gate, volume
from match_e370 import candidates_for_block, general_maximum_matching, summarize_block
from shape_e370 import fr_citations, numeric


HIERARCHIES = {13: "Small Business Administration", 16: "Federal Trade Commission"}


def edition_xml(title, year, section_pieces, watermark=""):
    subchap_open = '<SUBCHAP><HD>SUBCHAPTER A—Generated provisions</HD>' if title == 16 else ''
    subchap_close = '</SUBCHAP>' if title == 16 else ''
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE CFRDOC SYSTEM "file:///nonexistent-passive-object.dtd">
<CFRDOC><FMTR><TITLEPG><TITLENUM>{title}</TITLENUM><REVISED>Revised as of</REVISED>
  <DATE>as of january 1, {year}</DATE></TITLEPG></FMTR>
  <TITLE><CHAPTER><TOC><TOCHD><HD>Chapter I—{HIERARCHIES[title]}</HD></TOCHD>
    <PART><HD>PART 100—Index Only</HD><SECTION><SECTNO>§ 100.92</SECTNO><SUBJECT>Index</SUBJECT><P>Pay $123.</P></SECTION></PART>
  </TOC>
  {subchap_open}<PART><HD>PART 100—Generated reference material</HD>
  {section_pieces}
  <EFFDNOTP><REVTXT><SECTION><SECTNO>§ 100.94</SECTNO><SUBJECT>Not Body</SUBJECT><P>Ignore $422.</P></SECTION>
  </REVTXT></EFFDNOTP>
  </PART>{subchap_close}</CHAPTER></TITLE></CFRDOC>'''.encode()


def sec(slot, subject, main, citation, extra="", live=""):
    return (f'<SECTION><SECTNO>§ 100.{slot}</SECTNO><SUBJECT>{subject}</SUBJECT>'
            f'<P>{main}</P>{extra}<CITA>{citation}</CITA>{live}</SECTION>')


def synthetic(year):
    gain = year == 2022
    page = "111" if gain else "99"
    alpha = sec(1, "A. Matter", f"(a) Application charge is <E>$</E>{15 if gain else 12}.",
                f"[{'86' if gain else '85'} FR {page}, Jan. 1, {year}]")
    beta = sec(2, "B. Matter", f"(a) The fixed threshold is {15 if gain else 12} percent.",
               f"[{'86' if gain else '85'} FR {222 if gain else 98}, Jan. 1, {year}]")
    gamma = sec(3, "C. Matter", f"(a) The maximum duration is {15 if gain else 12} days.",
                f"[{'86' if gain else '85'} FR {333 if gain else 97}, Jan. 1, {year}]")
    stable = (
        sec(4, "Fixed charge", "(a) Registration charge remains $18.", "[84 FR 321, Jan. 1, 2019]"),
        sec(5, "Percentage rule", "(a) The fixed reporting cap is 17 percent.", "[84 FR 322, Jan. 1, 2019]"),
        sec(6, "Duration rule", "(a) The filing period is 14 days.", "[84 FR 323, Jan. 1, 2019]"),
    )
    change_cite_only = sec(7, "Editorial", "(a) The archival charge is $11.", "[86 FR 401]" if gain else "[85 FR 401]")
    combined = sec(8, "Grouped material", "No numeric candidate here.", "[83 FR 50]")
    fixed_format = sec(9, "Formatting only", "(a) Deposit equals $12.0." if gain else "(a) Deposit equals $12.00.",
                       "[83 FR 51]")
    forbidden_inline = sec(10, "Footnote exclusion", "(a) Charge $21<FTREF>Note</FTREF>.", "[82 FR 52]")
    nesting = f"<SUBPART><HD>Subpart A—Generated subset</HD><SUBJGRP><HD>Other heading</HD>{combined}</SUBJGRP></SUBPART>"
    return alpha + beta + gamma + "".join(stable) + change_cite_only + nesting + fixed_format + forbidden_inline


def by_title():
    all_results = {}
    for title in (13, 16):
        specs = [{"title": title, "volume": 1, "chapter": "I", "agency": HIERARCHIES[title],
                  "revision": f"{year}-01-01"} for year in (2021, 2022)]
        before, after = (volume(edition_xml(title, year, synthetic(year)), spec)[0]
                         for year, spec in zip((2021, 2022), specs, strict=True))
        assert len(before) == len(after) == 10
        assert not {row.section for row in before} & {"100.92", "100.94"}
        selected, failures = candidates_for_block(before, after)
        assert failures["same_value_different_print_literal_never_stable"] == 1
        assert failures["same_value_other_section_material_never_stable"] == 1
        assert failures["whole_section_exact_stable_including_citation_fields"] == 5
        assert {label.role for label in selected} == {"changed", "stable"} and len(selected) == 6
        result = summarize_block(before, after, specs)
        assert result["matched_classes"] == {"amount": 1, "percentage": 1, "duration": 1}
        assert result["independent_maximum_capacity"] == result["deterministic_matched_pairs"] == 3
        assert result["matched_edits_all_other_prose_identical"] == result["matched_edits_one_number_throughout_body"] == 3
        all_results[str(title)] = result
    decision = gate(all_results)
    assert decision["commissioning_gate_passed"] and decision["commissioning_matched_pairs"] == 6
    changed = {**all_results, "16": {**all_results["16"], "deterministic_matched_pairs": 1}}
    assert gate(changed)["commissioning_gate_passed"] is False


def numeric_cases():
    passing = [
        ("(a)(1) The fee is $1,234.01.", 123401, "$"),
        ("(a) The cap is 18%.", 1800, "%"),
        ("An interval is 2 days.", 200, "days"),
        ("An interval is 0.02 hours.", 2, "hours"),
    ]
    for text, value, unit in passing:
        actual = numeric(text, "(a)" if text.startswith("(") else "", 0)
        assert actual and actual.value_hundredths == value and actual.literal_unit == unit, text
    for rejected in ("The fee is −$11.", "The fee is $+11.", "The fee is $11.000.",
                     "The fee is $12,33.", "Take 14 days or fifteen days.", "Take five to 14 days.",
                     "Take 14 days through 15 days.", "The charge is $11 in 2021.",
                     "Apply 0 percent.", "A native ٢ beside $13.", "Foreign CAD$13.",
                     "A reference 6 CFR section 8.", "Between $11 and $12."):
        assert numeric(rejected, "", 0) is None, rejected
    fr, bad = fr_citations(["[86 FR 12,345, March 2, 2021; 87 Fed. Reg. 876, Apr. 1, 2022]"])
    assert fr == {(86, 12345), (87, 876)} and not bad
    fr, bad = fr_citations(["[86 FR 124-128]"])
    assert not fr and bad
    fr, bad = fr_citations(["86 FR 124, 128; 87 FR 876"])
    assert fr == {(87, 876)} and bad


def matching_oracle():
    rng = Random(370129)
    for n in range(1, 21):
        for _ in range(25):
            edges = [edge for edge in combinations(range(n), 2) if rng.random() < .3]
            got = general_maximum_matching(range(n), edges)
            other = nx.Graph(edges)
            assert len(got) == len(nx.algorithms.matching.max_weight_matching(other, maxcardinality=True))
            assert len({i for edge in got for i in edge}) == 2 * len(got)


if __name__ == "__main__":
    numeric_cases()
    by_title()
    matching_oracle()
    print("Independent content projections, numeric/citation controls, both title gates and 500 matching comparisons pass.")
