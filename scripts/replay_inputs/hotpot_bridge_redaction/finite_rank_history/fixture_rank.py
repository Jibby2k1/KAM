"""Check that the exact digest, rather than unordered membership, admits a list."""
from hashlib import sha256
import json

from replay_rank import compare


def main():
    list64=list(range(64))
    digest=sha256(json.dumps(list64,separators=(",",":")).encode()).hexdigest()
    keys=[("synthetic-one","fit",digest),("synthetic-two","test",digest)]
    rows,counts=compare(keys,[list64,list64[::-1]],80)
    assert rows=={"synthetic-one":{"split":"fit","ranked":list64}}
    assert counts=={"fit_archived":1,"fit_exact":1,"fit_unresolved":0,
                    "test_archived":1,"test_exact":0,"test_unresolved":1}
    try:
        compare(keys,[list64,list64[:1]*64],80)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate candidate IDs were admitted")
    print("Ordered rank hash, unresolved count, and repeated-ID rejection passed.")


if __name__=="__main__":
    main()
