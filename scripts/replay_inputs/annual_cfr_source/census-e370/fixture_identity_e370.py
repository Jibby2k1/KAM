"""Generated custody-free verification of E370 identity and XML security."""
from contract_e370 import ID_AUTH, Stop, lexical_security
from identity_e370 import identified_projection, identity


SPEC = {"title": 13, "volume": 1, "chapter": "I", "agency": "Small Business Administration",
        "revision": "2021-01-01"}
FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE CFRDOC SYSTEM "https://example.invalid/empty.dtd">
<CFRDOC REV="initials">
 <FMTR><TITLEPG><TITLENUM>13</TITLENUM><REVISED>Revised as of</REVISED><DATE><E>January 1, 2021</E></DATE></TITLEPG>
 <EXPLA><DATE>May 5, 2024</DATE><REV>Revised as of March 1, 2020</REV></EXPLA></FMTR>
 <TITLE><CFRTITLE><TITLEHD><HD>Title 13—Generated heading</HD></TITLEHD></CFRTITLE>
 <CHAPTER><HD>CHAPTER I—<E>SMALL BUSINESS</E> ADMINISTRATION</HD><TOC><PART><HD>PART 900—INDEX</HD></PART></TOC>
 <PART><HD>PART 101—GENERATED HEAD</HD><SECTION><SECTNO>§ 101.1</SECTNO><SUBJECT>Generated.</SUBJECT><P>Hidden text $55.</P></SECTION></PART></CHAPTER>
 <CHAPTER><CHAPNO>II</CHAPNO><AGENCY>Another agency</AGENCY></CHAPTER>
 </TITLE>
 <BMTR><CFRDOC><CHAPTER><HD>CHAPTER I—SYNTHETIC FILING</HD></CHAPTER></CFRDOC></BMTR>
</CFRDOC>"""


def fails(data, reason=None):
    try:
        identified_projection(data)
    except Stop as failure:
        assert reason is None or str(failure) == reason, str(failure)
    else:
        raise AssertionError("unsafe XML admitted")


def main():
    raw = FIXTURE.encode()
    report = identity(raw, SPEC)
    assert report["identity_qualified"] is True
    assert report["revision_date_verified"] is True and report["date_witnesses"] == 1
    assert report["explicit_revised_as_of_markers"] == 1 and report["body_chapter_candidates"] == 2
    assert report["matching_scope_chapters"] == 1 and report["target_scope_part_containers_observed"] == 1
    assert report["passive_external_DTD_ignored"] is True and "Hidden text" not in str(report)
    contradictory = FIXTURE.replace("<TITLE>", "<REV>Revised as of January 1, 2022</REV><TITLE>")
    changed = identity(contradictory.encode(), SPEC)
    assert changed["date_witnesses"] == 2 and changed["mismatched_designated_date_fields"] == 1
    assert changed["identity_qualified"] is False
    missing = FIXTURE.replace("<DATE><E>January 1, 2021</E></DATE>", "")
    assert identity(missing.encode(), SPEC)["revision_date_verified"] is False
    wrong_chapter = FIXTURE.replace("SMALL BUSINESS", "WRONG BUSINESS")
    assert identity(wrong_chapter.encode(), SPEC)["declared_body_chapter_verified"] is False
    wrong_title = FIXTURE.replace("<TITLENUM>13", "<TITLENUM>16")
    assert identity(wrong_title.encode(), SPEC)["title_verified"] is False
    wrong_volume = FIXTURE.replace('<CFRDOC REV="initials">', '<CFRDOC REV="initials"><VOL>2</VOL>')
    assert identity(wrong_volume.encode(), SPEC)["volume_reconciled"] is False
    simple = FIXTURE.replace('<!DOCTYPE CFRDOC SYSTEM "https://example.invalid/empty.dtd">', '')
    assert identity(simple.encode(), SPEC)["passive_external_DTD_ignored"] is False
    fails(b'<!DOCTYPE CFRDOC [<!ENTITY e "no">]><CFRDOC>&e;</CFRDOC>', "XML-entity-declaration-forbidden")
    fails(b'<!DOCTYPE CFRDOC []><CFRDOC/>', "XML-nonpassive-DTD-forbidden")
    fails(b'<!DOCTYPE CFRDOC SYSTEM "a"><CFRDOC>&unregistered;</CFRDOC>')
    fails(b'<NON_CFR/>', "ElementTree-root-not-CFRDOC")
    fails(b'<CFRDOC><P></CFRDOC>', "ElementTree-malformed-or-unsupported-XML")
    assert lexical_security(b'<CFRDOC><P>&amp; &#36;</P></CFRDOC>') is False
    local_toc = FIXTURE.replace('<HD>CHAPTER I—<E>SMALL BUSINESS</E> ADMINISTRATION</HD><TOC>',
                                '<TOC><TOCHD><HD>CHAPTER I—<E>SMALL BUSINESS</E> ADMINISTRATION</HD></TOCHD>')
    local_toc = local_toc.replace('January 1, 2021</E>', 'as of january 1, 2021</E>')
    observed = identity(local_toc.encode(), SPEC)
    assert observed["identity_qualified"] and observed["matching_chapters_anchored_by_local_TOC_TOCHD_HD"] == 1
    wrong = local_toc.replace('<TOCHD><HD>', '<FAIDS><HD>').replace('</HD></TOCHD>', '</HD></FAIDS>')
    assert not identity(wrong.encode(), SPEC)["declared_body_chapter_verified"]
    print("Two independent identity projections agree. Scoped dates, code hierarchy and passive DTD controls passed.")


if __name__ == "__main__":
    main()
