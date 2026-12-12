from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.load(open('results.json'))
g=np.array([r['gains'] for r in d.values()])*1000
c=np.array([r['common'] for r in d.values()])*1000
x=g.mean((0,1));fixed=c.mean((0,1))
labels=['Original','Compact','Spaced','Compact history','Spaced history','Compact suffix','Spaced suffix','Compact commas','Spaced commas','Compact periods','Spaced periods','Move space after mark']
src=['FineWeb','C4','arXiv','PubMed']
tests=['Web spaced − compact','Science spaced − compact','Reduction in domain gap','Half of original gap − compact gap','Science suffix alone','Science history alone']
lines=['# What does a space before punctuation change?','','[Protocol](PLAN.md) · [Scores](results.json) · [Data checks](tapes.log) · [Case and punctuation](../conventions/README.md) · [Where loss changed](../native/README.md)','','![Effect of punctuation spacing](spacing.png)','','## What the model saw','','Two small language models read the same text. Both train on true next tokens. One also learns a fixed distribution of first bytes from the training set at intact boundaries. We measure the loss of the ordinary model minus the loss of that model. Positive means the auxiliary objective helped. Both dot and radial were tested with nine starts and two encodings. See the [training comparison](../../byte-regularization/README.md).','','Take the example “a cat, a dog.” In compact text, the comma follows the word directly. In spaced text, the same phrase reads “a cat , a dog.” We edit only eligible commas and periods followed by a space. History edits hold all target tokens fixed. Suffix edits change both the targets and their teacher-forced context. The last control moves an existing space across the punctuation while preserving byte count. No edited window required clipping.','','All panels are development material. Each has 576 groups of four windows scored after calibrating on separate groups. Rates measure the code length of the specified token sequence divided by suffix bytes. They are not marginal likelihoods over all segmentations. All 108 checkpoint hashes matched, as did every original calibrated group score.','','## Savings per suffix byte','','Millibits per byte. Each entry gives uncalibrated / calibrated / calibrated with original byte denominator. The last number checks how much the change in length affects the comparison.','','| Edit | FineWeb | C4 | arXiv | PubMed |','|---|---:|---:|---:|---:|']
for j,l in enumerate(labels):
 lines.append('| '+l+' | '+' | '.join(f'{x[i,j,0]:+.2f} / {x[i,j,1]:+.2f} / {fixed[i,j,1]:+.2f}' for i in range(4))+' |')
lines+=['','## Registered contrasts','','Calibrated estimates with actual byte counts. Intervals use 20,000 paired group bootstrap draws conditional on the models and calibration, adjusted across 12 tests. A check requires an interval excluding zero and all seeds agreeing on direction. A positive fourth contrast means more than half the original gap disappeared under compact formatting.','','| Comparison | Dot | Radial |','|---|---:|---:|']
for i,l in enumerate(tests):
 cells=[]
 for arm,r in d.items():
  a,b,h=1000*np.array([np.mean(r['seeds'],0)[i,1],r['lo'][i],r['hi'][i]])
  cells.append(f"{a:+.2f} [{b:+.2f}, {h:+.2f}]"+(' ✓' if r['passed'][i] else ''))
 lines.append('| '+l+' | '+' | '.join(cells)+' |')
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
fig,ax=plt.subplots(1,2,figsize=(11.4,5.5),sharey=True)
fig.patch.set_facecolor('#f9f8f4');fig.subplots_adjust(left=.11,right=.96,wspace=.12,bottom=.22,top=.72)
fig.text(.045,.91,'The same words, one space apart',fontsize=21,weight='bold',color='#142942')
fig.text(.045,.829,'Loss saved by the auxiliary objective   /   Positive favors the histogram   /   Nine starts for each architecture',fontsize=11,color='#375375')
for a,(j,k),title in zip(ax,[(1,2),(3,4)],['Edit history and suffix','Edit history only']):
 a.set_title(title,loc='left',fontsize=14,weight='bold',pad=13)
 a.set_facecolor('#f9f8f4');a.spines[:].set_visible(False)
 a.set_yticks(range(4),src);a.tick_params(length=0,pad=6)
 a.set_ylim(3.5,-.5);a.grid(axis='x',alpha=.2);a.axvline(0,color='#555d6b',lw=1)
 for i in range(4):
  a.plot(x[i,[j,k],1],[i-.1,i+.1],color='#9da4aa',lw=1.8)
  for idx,color,marker,off in [(j,'#09756a','o',-.1),(k,'#b94a26','D',.1)]:
   a.scatter(x[i,idx,1],i+off,s=55,c=color,marker=marker,zorder=4)
 a.set_xlabel('Millibits per suffix byte',labelpad=9)
lo,hi=x[:,1:5,1].min(),x[:,1:5,1].max()
for a in ax:a.set_xlim(lo-3,hi+3)
fig.text(.045,.055,'●   Compact    “cat, dog”',color='#09756a',weight='bold')
fig.text(.30,.055,'◆   Spaced    “cat , dog”',color='#b94a26',weight='bold')
fig.text(.58,.055,'Only the right panel keeps every target fixed.',color='#142942')
fig.savefig('spacing.png',dpi=150)
out=json.loads(Path('absolute.json').read_text())
val=np.mean(list(out.values()),(0,1))[...,1]
lines=['','## How hard was each version?','','Calibrated code lengths in bits per suffix byte. Each cell gives ordinary / histogram. A wider gap can arise because both models become worse and the ordinary model loses more. These scores describe the specified edited sequences. Their byte strings and token counts can differ.','','| Source | Original | Compact | Spaced | Moved space |','|---|---:|---:|---:|---:|']
for j,n in enumerate(['FineWeb','C4','arXiv','PubMed']):
 lines.append('| '+n+' | '+' | '.join(f'{val[0,j,k]:.5f} / {val[1,j,k]:.5f}' for k in [0,1,2,11])+' |')
print('\n'.join(lines))
with open('REPORT.md','a') as f:f.write('\n'.join(lines)+'\n')
