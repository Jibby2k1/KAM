"""Count public baseline arXiv citations separately from dataset ingestion signals."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


DOMAINS=('README.md','docs','scripts','reports','results','slurm','kam')
CITATION=re.compile(r'https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html)/(?P<base>[0-9]{4}\.[0-9]{4,5}|[a-z][A-Za-z.-]*/[0-9]{7})'
                    r'(?:v[1-9][0-9]*)?(?:\.pdf)?',re.I)
SOURCE_MARKERS=(
    ('official_metadata_url',r'export\.arxiv\.org/(?:api|oai2)|oaipmh\.arxiv\.org|rss\.arxiv\.org/(?:rss|atom)'),
    ('explicit_arxiv_corpus',r'\barXiv[_ -]?(?:raw|metadata|corpus|dataset|snapshot|history|revision[-_ ]records)\b'),
    ('arxiv_data_distribution',r'(?:huggingface\.co/datasets/[^\s)]*arxiv|datasets/arxiv|arxiv-metadata-oai|kaggle[^\s)]*arxiv)'),
)


def git(root,*args):
    return subprocess.run(['git','-C',str(root),*args],check=True,capture_output=True,text=True).stdout


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument('--repo',type=Path,required=True)
    a.add_argument('--commit',required=True)
    q=a.parse_args()
    commit=git(q.repo,'rev-parse',q.commit).strip()
    cases=set()
    mentions=[]
    classifications={x:0 for x,_ in SOURCE_MARKERS}
    tracked=git(q.repo,'grep','-I','-l','-i','-e','arxiv',commit,'--',*DOMAINS).splitlines()
    for item in tracked:
        prefix,_,rel=item.partition(':')
        if prefix!=commit or not rel.endswith(('.py','.md','.json','.toml','.txt','.sbatch','.csv','.yaml','.mjs','.js','.lean')):
            continue
        try:
            raw=git(q.repo,'show',f'{commit}:{rel}')
        except UnicodeDecodeError:
            continue
        hit=list(CITATION.finditer(raw))
        if hit:
            mentions.append(rel)
        cases.update(m['base'].lower() for m in hit)
        for kind,word in SOURCE_MARKERS:
            classifications[kind]+=bool(re.search(word,raw,re.I))
    locked_ref_hash=sha256(('\n'.join(sorted(cases))+'\n').encode()).hexdigest()
    report={'status':'tracked_public_source_snapshot_screen','commit':commit,
            'direct_bibliography_reference_files':len(mentions),'distinct_literal_arxiv_base_ids_in_citations':len(cases),
            'bibliographic_id_reservation_sha256':locked_ref_hash,'dataset_marker_file_counts':classifications,
            'tracked_paths_examined':list(DOMAINS),'original_article_bodies_opened':0,'native_arxiv_data_requests':0,
            'private_or_pretraining_exposures_certified':False}
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
