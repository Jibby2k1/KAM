from analyze import *
total=v[...,0].mean(1).sum((2,4))
den=n.sum((0,2))
assert den.sum()==1843200 and den[2]-den[1]==sum(int(z[2].sum()-z[1].sum()) for z in n)
print('## When the trigger switches\n')
print('Descriptive loss saved by the current trigger over the delayed trigger, weighted by target count across sources. Both models trained under their own rule. Loss differences can persist where the rules agree.\n')
print('| Event | Targets | Dot nats per token | Radial nats per token | Dot total nats | Radial total nats |')
print('|---|---:|---:|---:|---:|---:|')
d=total[:,3]-total[:,0]
for j,label in enumerate(['Both off','Turns off','Turns on','Both on']):
 print(f'| {label} | {den[j]:,} | {d[0,j]/den[j]:+.4f} | {d[1,j]/den[j]:+.4f} | {d[0,j]:+.0f} | {d[1,j]:+.0f} |')
