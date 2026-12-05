"""Build three new book-held corpora without previous normalized paragraphs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from extract import child,local,paragraphs,prose

BOOKS={
    "osbooks-introduction-philosophy":"philosophy",
    "osbooks-principles-economics-bundle":"economics",
    "osbooks-writing-guide":"writing",
}


def norm(text):
    return " ".join(text.casefold().split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def modules(collection):
    def leaf_groups(group):
        entries=list(child(group,"content"))
        children=[item for item in entries if local(item)=="subcollection"]
        if children:
            # Unit-level orientation modules are not part of a prose chapter.
            for node in children:
                yield from leaf_groups(node)
        else:
            direct=[item.attrib["document"] for item in entries if local(item)=="module"]
            if direct:
                yield prose(child(group,"title")),direct
    chapters=(entry for node in child(collection,"content")
              if local(node)=="subcollection" for entry in leaf_groups(node))
    for i,(title,ordered) in enumerate(chapters):
        yield i,title,ordered


def build(root,prior):
    old={norm(p) for batch in json.loads(prior.read_text()).values()
         for text in batch.values() for p in text.splitlines()}
    copies=Counter()
    drafts={}
    books={}
    for repo,domain in BOOKS.items():
        base=root/"raw"/repo
        collection,=sorted((base/"collections").glob("*.collection.xml"))
        record=ET.parse(collection).getroot()
        order=list(modules(record))
        metadata=child(record,"metadata")
        books[domain]={"repo":repo,"license":next(x.attrib["url"] for x in metadata.iter()
                                                  if x.tag.endswith("}license")),
                       "collection_file":collection.name,
                       "ordered_chapter_hash":digest(json.dumps(order,ensure_ascii=False))}
        chapters=[]
        for number,title,wanted in order:
            para=[]
            for module in wanted:
                path=base/"modules"/module/"index.cnxml"
                doc=ET.parse(path).getroot()
                para.extend(paragraphs(child(doc,"content")))
            copies.update(map(norm,para))
            chapters.append((number,para))
        drafts[domain]=chapters
    documents={}
    for domain,chapters in drafts.items():
        selected={}
        repeated=previous=short=0
        for number,para in chapters:
            repeated+=sum(copies[norm(p)]>1 for p in para)
            previous+=sum(norm(p) in old for p in para)
            kept=[p for p in para if copies[norm(p)]==1 and norm(p) not in old]
            if len(kept)<5:
                short+=1
            else:
                selected[f"{domain}:{number:02}"]="\n".join(kept)
        documents[domain]=selected
        books[domain].update({"chapters":len(selected),"duplicate_paragraphs":repeated,
                              "prior_paragraph_overlaps":previous,"short_exclusions":short,
                              "bytes":sum(len(text.encode()) for text in selected.values())})
    return documents,books


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("prior",type=Path)
    p.add_argument("out",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args()
    documents,books=build(a.root,a.prior)
    text=json.dumps(documents,ensure_ascii=False,separators=(",",":"))+"\n"
    a.out.write_text(text)
    a.receipt.write_text(json.dumps({"books":books,"documents_sha256":digest(text)},indent=2,sort_keys=True)+"\n")
