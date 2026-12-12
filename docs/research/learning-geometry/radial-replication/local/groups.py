from analyze import *
# Position-weighted within source, then pool corresponding targets across sources.
total=v[...,0].mean(1).sum((2,4))
den=n.sum((0,2))
assert den.sum()==1843200
print('## Which positions account for the difference?\n')
print('These descriptive means pool targets over all four datasets, weighted by position count. Length zero means the original fragment rule did not fire. Each column gives loss saved relative to Raw, in nats per token. The effect at one position can include changes to earlier context and training.\n')
print('| Decoder | Input | '+' | '.join(f'Length {k} ({z:,})' for k,z in zip([0,2,3,4,5],den))+' |')
print('|---|---|---:|---:|---:|---:|---:|')
for h,arm in enumerate(arms):
 for c in range(1,7):
  row=(total[h,0]-total[h,c])/den
  print('|',arm,'|',names[c],'|',' | '.join(f'{x:+.4f}' for x in row),'|')
