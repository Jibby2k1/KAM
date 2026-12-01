"""Override the original E145 scratch path while running the exact E149 source."""
from argparse import ArgumentParser,REMAINDER
import importlib
from pathlib import Path
import sys
import qualify

p=ArgumentParser(description=__doc__)
p.add_argument("--prior-root",type=Path,required=True)
p.add_argument("module",choices=("qualify","verify_author_loader","build_stage","prepare_scorer_strata"))
p.add_argument("parameters",nargs=REMAINDER)
a=p.parse_args()
qualify.PRE=a.prior_root.resolve()
module=importlib.import_module(a.module)
sys.argv=[module.__file__,*a.parameters]
module.main()
