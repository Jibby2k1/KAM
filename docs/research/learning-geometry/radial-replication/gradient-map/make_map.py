import json
from analyze import *
rows={(r['model'],int(r['step']),r['scaling'],r['donor'],r['source']):r for r in csv.DictReader(open('effects.csv'))}
def grid(m,j,s,v):
 k=['saving','reverse','saving','linear','group','within'][v]
 return [[float(rows[m,j,s,('sham_' if v==2 else '')+a,b][k]) for b in sources] for a in sources]
data=[[[[grid(m,j,s,v) for v in range(6)] for s in ['raw','adam']] for j in checks] for m in models]
Path('gradient-map.js').write_text(Path('map.template').read_text().replace('DATA',json.dumps(data,separators=(',',':'))))
