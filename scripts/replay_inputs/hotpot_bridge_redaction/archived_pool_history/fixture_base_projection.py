"""Check source-derived role separation and the union of shared histories."""
from project_base_history import add_article
import cohort


def main():
    key_dict={"earlier":set(),"later":set()}
    flags={"earlier":1,"later":2}
    add_article("A shared title","An exact sentence belongs to both verified previous research roles.",3,flags,key_dict)
    add_article("A separate title","The second source is solely reserved by the first role.",1,flags,key_dict)
    assert cohort.token("title","a shared title") in key_dict["earlier"] & key_dict["later"]
    assert cohort.token("title","a separate title") in key_dict["earlier"] - key_dict["later"]
    assert cohort.token("sentence","an exact sentence belongs to both verified previous research roles") in key_dict["later"]
    print("Shared article and sentence keys project only into authenticated role memberships.")


if __name__=="__main__":
    main()
