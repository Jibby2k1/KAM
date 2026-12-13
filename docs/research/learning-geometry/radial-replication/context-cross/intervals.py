import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
with open('tests.csv') as f:
    rows = list(csv.DictReader(f))
ink = '#182f41'
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(left=.23, right=.97, top=.73, bottom=.23, wspace=.15)
fig.text(.04,.89,'Does more context change the radial advantage?',weight='bold',color=ink,fontsize=20)
fig.text(.04,.805,'Top pair shows the local advantage. Bottom pair shows how much that advantage changes with full attention.',color=ink,fontsize=11)
for col, (metric,title) in enumerate([('cal','Loss saved in millinats per token'),('logrank','Log rank saved × 1,000')]):
    ax = axes[col]
    ax.axvline(0,color=ink,lw=1.2)
    ax.axhspan(-.5,1.5,color='#eff4f5')
    for row in rows:
        if row['metric'] != metric: continue
        a = row['panel']=='grants'
        y = 2*(row['contrast']=='local')+a
        x,lo,hi = [1000*float(row[k]) for k in ('estimate','lo','hi')]
        color = '#28648c' if a else '#ac451b'
        ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=color,fmt='o' if a else 'D',capsize=5,lw=2)
        ax.text(x,y+.20,f'{x:+.2f}',ha='center',color=color,weight='bold')
    ax.set_title(title,fontsize=12,color=ink,pad=9)
    ax.set_ylim(-.5,3.6)
    ax.margins(x=.13)
    ax.set_yticks(range(4),['Change  ·  Meetings','Change  ·  Grants','Local  ·  Meetings','Local  ·  Grants'] if col==0 else [])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(length=0,pad=7,colors=ink)
fig.text(.04,.07,'Bars show adjusted bootstrap intervals across six starts and four batch orders. Both text panels are fixed.',color=ink,fontsize=11)
fig.savefig('intervals.png',dpi=165)
