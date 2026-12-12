from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
results=json.loads(Path('scores.json').read_text())
arrays=lambda k: np.array([r[k] for r in results.values()])
x=arrays('metrics');b=arrays('beta');g=arrays('geometry')
gain=(x[:,:,:1]-x)*1000
labels=['Ordinary','Rolled labels','Fit histogram','Independent labels','Uniform bytes','Intact histogram','Intact roll','Uniform tokens']
fig,axes=plt.subplots(1,2,figsize=(11.5,5.7),sharey=True)
fig.subplots_adjust(left=.207,right=.96,wspace=.18,bottom=.21,top=.755)
fig.patch.set_facecolor('#fbfaf6')
fig.text(.055,.911,'Does the gain survive confidence calibration?',fontsize=20,color='#152844',weight='bold')
fig.text(.055,.842,'Relative to ordinary training   /   Four development sources   /   Nine paired starts per architecture',fontsize=11,color='#39516c')
for i,(ax,src,title) in enumerate(zip(axes,[slice(0,2),slice(2,4)],['Web   ·   FineWeb and C4','Science   ·   arXiv and PubMed'])):
 ax.set_facecolor('#fbfaf6')
 ax.set_title(title,loc='left',weight='bold',color='#152844',fontsize=12,pad=13)
 ax.axvline(0,color='#495363',lw=1)
 ax.spines[:].set_visible(False);ax.grid(axis='x',alpha=.18)
 ax.set_yticks(np.arange(7),labels=labels[1:],fontsize=10)
 ax.tick_params(axis='both',length=0,pad=6)
 ax.set_ylim(6.6,-.6)
 z=gain[:,:,1:,src,:,:2].mean((3,4))
 a=z.mean((0,1))
 for j,(l,r) in enumerate(a):
  ax.plot([l,r],[j,j],lw=2,color='#c2c4c3')
  for t,c in enumerate(['#c65025','#017870']):
   ax.scatter(z[:,:,j,t].flatten(),np.tile(np.arange(9)-4,2)*.028+j,s=7,color=c,alpha=.23)
   ax.scatter(a[j,t],j,s=60,color=c,zorder=4,marker=['o','D'][t],edgecolors='#fbfaf6')
 ax.set_xlabel('Loss saved (millinats per token)',labelpad=10)
for ax in axes:ax.set_xlim(min(a.get_xlim()[0] for a in axes),max(a.get_xlim()[1] for a in axes))
fig.text(.055,.05,'●   Raw',color='#c65025',weight='bold')
fig.text(.17,.05,'◆   Calibrated',color='#017870',weight='bold')
fig.text(.39,.05,'Small points show individual fits. Positive values favor the intervention.',color='#39516c')
fig.savefig('calibration.png',dpi=160)
lines=['# What does shuffling byte labels teach?','','[Design](PLAN.md) · [Mathematical scope](MATH.md) · [Seed scores](scores.json) · [Accounting](receipts/accounting.txt)','','![Loss saved](calibration.png)','','Each cell gives raw then calibrated savings in millinats per native token against the ordinary baseline under the same calibration procedure. Positive is better. Equal averages over the two architectures, nine starts and two encodings. Calibration uses 192 groups per panel. Scoring uses 576 separate groups of four windows. All panels were previously opened.','','| Training | FineWeb | C4 | arXiv | PubMed |','|---|---:|---:|---:|---:|']
for i in range(1,8):
 lines.append('| '+labels[i]+' | '+' | '.join(f'{r:+.2f} / {s:+.2f}' for r,s in gain[:,:,i].mean((0,1,3))[:,:2])+' |')
lines.extend(['','## Registered contrasts','','Paired intervals use 20,000 draws resampling groups within panels, with Bonferroni adjustment for 20 intervals. The fits and calibration groups are fixed. Positive costs mean worse performance. Equivalence requires the full interval inside ±3 millinats.','','| Contrast | Dot | Radial |','|---|---:|---:|'])
for u,v in zip(*[r['tests'] for r in results.values()]):
 lines.append('| '+u['label']+' | '+' | '.join(f"{a['avg']*1000:+.2f} [{a['lo']*1000:+.2f}, {a['hi']*1000:+.2f}]"+(' ✓' if a['passed'] else '') for a in [u,v])+' |')
lines.extend(['','## Ordinary training trajectory','','For hypothetical independent byte labels at 128 fixed fit contexts, averaged across starts and architectures. The variance fraction divides mean covariance trace by mean total squared logit gradient.','','| Updates | Squared mean gradient | Trace | Variance fraction |','|---|---:|---:|---:|'])
for step,(m,v) in zip([0,128,512],g[:,:,0].mean((0,1))):
 lines.append(f'| {step} | {m:.5f} | {v:.5f} | {v/(m+v):.1%} |')
Path('REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[10:18]))
print('accuracy gains pp',(-gain[:,:,:,:,:,2]/10).mean((0,1,4)))
print('beta',b.mean((0,1,4)))
