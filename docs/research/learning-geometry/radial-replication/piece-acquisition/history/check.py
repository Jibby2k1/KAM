import csv
v=list(csv.DictReader(open('scores.csv')))
r=list(csv.DictReader(open('contrasts.csv')))
assert len(v)==len(r)==100
assert sum(e['adjusted']=='True' for e in r)==20
for e in r:
 match={s['arm']:float(s['nll']) for s in v if all(s[k]==e[k] for k in ['subset','decoder','panel'])}
 b,x,y,u,z=[match[a] for a in ['base','sham','sham_removed','flag','flag_removed']]
 expected={'G':b-u,'H':z-u,'S':y-x,'R':b-z,'H-S':(z-u)-(y-x)}
 assert abs(1000*expected[e['contrast']]-float(e['millinats']))<1e-8
 assert (e['pass_positive']=='True')==(e['adjusted']=='True' and float(e['lo'])>0 and int(e['positive'])>=8)
print('All 100 contrasts recovered from score means. Family of 20 decisions checked.')
