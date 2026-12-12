from model import *
from pathlib import Path
import sys
# Only prediction inputs are model bytes and token windows.
out=Path(sys.argv[1])
for panel in ['held','joss']:
    x=np.load(panel+'.npy')
    assert x.shape==({'held':1536,'joss':2567}[panel],129) and 0<=x.min()<=x.max()<V
    scores={}
    for f in sorted(out.glob('*.wb')):
        tables=decode(f.read_bytes())
        scores[f.stem]=score(tables,x)
        del tables
    np.savez(out/(panel+'-windows.npz'),**scores)
