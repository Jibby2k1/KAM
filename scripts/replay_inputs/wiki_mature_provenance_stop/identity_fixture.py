"""Small independent cases for mature revision deadlines, aliases and source shape."""
from argparse import Namespace
from pathlib import Path
from collections import Counter

from mature_identity import Q, cutoff, historical_root, locked_imports, prefilter


class Answers:
    def __init__(self,history):
        self.history=history
    def get(self,label,params):
        assert label=="one-page-two-earliest-historical-revisions"
        assert params["rvprop"]=="ids|timestamp"
        return {"query":{"pages":[{"pageid":8,"revisions":self.history}]}}


def main():
    a=Namespace(e195=Path(__file__).resolve().parent.parent/"native_mixture_source_e195")
    q,c=locked_imports(a)
    root={"revid":100,"parentid":0,"timestamp":"2017-01-01T00:00:00Z"}
    second={"revid":101,"parentid":100,"timestamp":"2026-05-19T00:00:00Z"}
    assert historical_root(Answers([root,second]),8,q,c)==("historical_two_cutoff_pass",(root,second))
    assert historical_root(Answers([root,{**second,"timestamp":"2026-05-19T00:00:01Z"}]),8,q,c)[0]==(
        "historical_nonroot_less_than_180_days_before_cutoff")
    assert historical_root(Answers([{**root,"timestamp":"2016-12-31T23:59:59Z"},second]),8,q,c)[0]==(
        "earliest_visible_root_before_2017")
    assert historical_root(Answers([root,{**second,"parentid":99}]),8,q,c)[0]==(
        "ancestral_public_history_unresolved")
    base={"timestamp":"2026-11-15T00:00:00Z","revid":200,"parentid":199}
    main={"contentmodel":"wikitext","sha1":"0"*40,"size":12000}
    page={"pageid":8,"revisions":[{**base,"slots":{"main":main}}]}
    assert cutoff(None,page,q)[0]=="cutoff_value_size_and_revision_pass"
    main["size"]=239999
    assert cutoff(None,page,q)[0]=="cutoff_value_size_and_revision_pass"
    main["size"]=240001
    assert cutoff(None,page,q)[0]=="cutoff_value_byte_band_failure"
    main["sha1hidden"]=True
    assert cutoff(None,page,q)[0]=="cutoff_value_authority_missing"
    groups={"Q1":["Prior Alias","First","Fresh"],"Q2":["Second"],"Q3":[],"Q4":[]}
    lookup={"Prior Alias":({"pageid":1},{"prior title"}),"First":({"pageid":8,"pageprops":{"wikibase_item":"Q1"}},{"First"}),
            "Fresh":({"pageid":9},{"Fresh"}),"Second":({"pageid":18,"pageprops":{"wikibase_item":"Q1"}},{"Second"})}
    counts={k:Counter() for k in Q}
    fresh=prefilter(groups,lookup,({"prior title"},set(),None),counts,q)
    assert len(fresh["Q1"])==2 and len(fresh["Q2"])==0 and counts["Q1"]["prior_title_or_page_collision"]==1
    assert counts["Q2"]["cross_frame_page_or_subject_repeat"]==1
    print("Mature Wiki fixed clocks, snapshot field gates, alias and connected subject controls passed.")


if __name__=="__main__":
    main()
