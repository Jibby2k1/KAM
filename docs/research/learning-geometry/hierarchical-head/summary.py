from analysis import *
d=json.load(open('results.json'))
v=np.array([r['metrics'] for r in d.values()])
m=v.mean((0,1,3))
f=np.array([r['full'] for r in d.values()]).mean((0,1,3))
g=np.array([r['trajectory'] for r in d.values()])
# Weight-space projection after eliminating constant shifts
ratio=g[:,:,:, :,1]/np.maximum(g[:,:,:,:,0],1e-20)
sv=g[...,3:]
effective=g[...,0]**2/np.maximum((sv**4).sum(-1),1e-20)
lines=['# Can a constrained readout improve a frozen model?','','[Predeclared comparisons](PLAN.md) · [All scores](results.json) · [Mechanism](MATH.md) · [Lean audit](GroupHead.audit)','','![Readout learning](heads.png)','','The body learned from 4,096 FineWeb windows. It then stayed fixed as each head saw the remaining 12,288 windows once. Scores average two architectures, nine paired starts and two encodings. Temperatures were fitted on separate groups at the freeze point and fixed for all arms. All panels were opened. The unit of resampling is a host or paper.','','## Calibrated native loss','','Nats per token, lower is better. The continued model trained every weight for all 512 updates and uses its own calibration. It is a reference for the cost of freezing early.','','| Model | FineWeb | C4 | arXiv | PubMed |','|---|---:|---:|---:|---:|']
for i,label in enumerate(spec+['continued']):
 arr=m[:,0,i,0] if i<len(spec) else f
 lines.append('| '+label+' | '+' | '.join(f'{a:.5f}' for a in arr)+' |')
lines+=['','## Components averaged within each domain','','Savings relative to the frozen body. Positive is better. Native, byte, within, raw and pair-matched columns use millinats per token. Compact is millibits per suffix byte. Accuracy is the change in percentage points.','','| Domain | Arm | Native | Byte | Within | Raw | Matched | Compact | Accuracy |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for domain,z in zip(['Web','Science'],[m[:2].mean(0),m[2:].mean(0)]):
 for i,label in enumerate(spec[1:],1):
  s=z[:,0]-z[:,i]
  a,b,acc,raw=s[0]
  lines.append(f'| {domain} | {label} | '+' | '.join(f'{1000*t:+.3f}' for t in [a,b,a-b,raw,s[2,0],s[1,0],-acc/10])+' |')
lines+=['','## Geometry at the end of training','','Averaged over fits. The projection column is the percentage of centered weight energy explained by first-byte membership. Effective rank uses the participation ratio of squared singular values. RMS is the centered logit change on a fixed training probe.','','| Arm | Projection | Effective rank | Logit RMS |','|---|---:|---:|---:|']
for i,label in enumerate(spec[2:]):
 lines.append(f'| {label} | {100*ratio[:,:,-1,i].mean():.2f}% | {effective[:,:,-1,i].mean():.2f} | {g[:,:,-1,i,2].mean():.4f} |')
lines+=['','## Registered tests','','Savings for group+hist vs each control in thousandths of the corresponding loss unit. Each interval uses 40,000 paired group resamples, adjusted for 64 tests and conditional on nine fits. Every start and the lower bound must be positive.','','| Model | Domain | Control | Native | Compact |','|---|---|---|---:|---:|']
count=0
for arm,r in d.items():
 for domain,row in zip(['Web','Science'],r['rows']):
  for j,idx in enumerate(others):
   cells=[]
   for k in [0,1]:
    passed=row['passed'][k][j];count+=int(passed)
    u,l,h=1000*np.array([np.mean(row['seeds'],0)[k,j],row['lo'][k][j],row['hi'][k][j]])
    cells.append(f'{u:+.2f} [{l:+.2f}, {h:+.2f}]'+(' ✓' if passed else ''))
   lines.append(f'| {arm} | {domain} | {spec[idx]} | '+' | '.join(cells)+' |')
lines+=['',f'{count} of 64 passed. All 64 were required.']
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print(count,'of 64')
