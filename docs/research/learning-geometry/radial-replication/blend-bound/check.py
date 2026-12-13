import csv,math
from pathlib import Path
def scores(path):
 return {(r['arch'],r['variant']):float(r['cal']) for r in csv.DictReader(open(path))}
ds={(r['panel'],r['metric']):float(r['millinats']) for r in csv.DictReader(open('effects.csv'))}
for panel in ['rfc','cordis']:
 b=scores('../xpieceblendbound-v1/'+panel+'_scores.csv')
 def eq(k,v):assert abs(ds[panel,k]-v*1000)<1e-8,(k,v)
 for a in ['dot','radial']:
  def gain(prefix):return b[a,prefix+'Ordinary']-b[a,prefix+'Direct']
  eq(a+'_blend',gain('fixed'))
  eq(a+'_fixed_minus_dev_gain',gain('fixed')-gain('dev'))
  if panel=='rfc':
   r=scores('../xpieceanchor-v1/scores.csv')
   eq(a+'_standalone',r[a,'ordinary']-r[a,'direct'])
  assert abs(ds[panel,a+'_standalone']/2+ds[panel,a+'_gap_change']-ds[panel,a+'_blend'])<1e-10
 eq('anchored_dot_minus_radial',b['dot','fixedDirect']-b['radial','fixedDirect'])
 eq('radial_extra_gain',b['dot','fixedDirect']-b['radial','fixedDirect']-b['dot','fixedOrdinary']+b['radial','fixedOrdinary'])
print('Both panels verified against aggregate blend tables. RFC standalone agrees. All decompositions close.')
