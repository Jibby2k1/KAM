"""Check the 64 fitted subsets in all 720 orders and draw the transfer result."""
from itertools import permutations
from pathlib import Path
import json, math, hashlib
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np

root=Path(__file__).resolve().parent

def read(f):return json.loads((root/f).read_text())
def digest(f):return hashlib.sha256((root/f).read_bytes()).hexdigest()
def close(x,y):
    assert abs(x-y)<1e-10,(x,y)

def check():
    prior=read('MEMBERSHIP_RESULTS.json')
    subsets=read('FEATURE_COALITIONS.json')
    fresh=read('MEMBERSHIP_CONFIRM_RESULTS.json')
    assert fresh['pilot']==subsets['membership']==digest('MEMBERSHIP_RESULTS.json')
    assert fresh['effects']==digest('FEATURE_COALITIONS.json')
    assert all(a['sets']==subsets['hashes'][k]['sets'] for k,a in fresh['ids'].items())
    s=fresh['source']
    assert s['role']=='frbsf' and (s['groups'],s['documents'],s['windows'],s['targets'])==(63,63,756,86961)
    assert fresh['primary']['targets']==s['targets'] and fresh['first_window']['targets']==7310
    for r in [*prior['scores'].values(),fresh['primary'],fresh['first_window']]:
        assert r['max_normalization']<1e-10 and r['max_identity']<1e-10
        for k,x in r['levels'].items():
            close(math.exp(x['token']),x['ppl'])
            close(x['hit']+x['miss'],x['token'])
            assert sum(row[0] for row in x['pooled_deciles'])==3*r['targets']
            close(sum(abs(u-v) for _,u,v in x['pooled_deciles'])/(3*r['targets']),x['ece10'])
            if k=='geometry':continue
            d=r['geometry_over'][k]
            close(d['mean'],sum(d['by_seed'].values())/3)
            close(d['mean'],d['hit']+d['miss'])
            close(d['mean'],x['token']-r['levels']['geometry']['token'])
            close(d['mean'],x['event']-r['levels']['geometry']['event'])
    pp=fresh['primary']['geometry_over']
    assert len(prior['controls'])==9
    assert fresh['primary_pass']==all(min(pp[k]['by_seed'].values())>=(.005 if k=='combined' else .001)
                       and pp[k]['interval'][0]>0 for k in prior['controls'])
    assert fresh['both_strata']==(min(pp['combined'][k] for k in ('hit','miss'))>=0)
    for kind,n in [('drop_date',63),('drop_month',23)]:
        for k,v in fresh['robust'][kind].items():
            assert v['n']==n and v['clears']==(v['min_seed']>=(.005 if k=='combined' else .001))
    rows=[(prior['scores'][k],subsets['scores'][k]) for k in ('diagnostic','apnic','datacite')]
    rows.append((fresh['primary'],fresh['secondary']))
    for primary,b in rows:
        assert primary['targets']==b['tokens']
        values=b['subsets']
        assert len(values)==64
        close(values[0],primary['levels']['spline8']['token'])
        close(values[63],primary['levels']['geometry']['token'])
        close(values[0]-values[63],b['full_over_spline']['mean'])
        close(values[19]-values[63],b['full_over_no_entropy']['mean'])
        close(b['full_over_gap']['mean']+b['gap_over_spline']['mean'],values[0]-values[63])
        e=b['full_over_no_entropy']
        assert b['entropy_pass']==(min(e['by_seed'])>=.001 and e['interval'][0]>0)
        assert b['compact_pass']==(b['gap_over_spline']['mean']>=.9*(values[0]-values[63])>0)
        phi=np.zeros(6)
        for order in permutations(range(6)):
            mask=0
            for i in order:
                new=mask|(1<<i)
                phi[i]+=values[mask]-values[new]
                mask=new
        names=['native_odds','log_width','native_entropy','learned_entropy','conditional_tv','outside_entropy']
        for j,k in enumerate(names):
            close(phi[j]/720,b['shapley'][k]['mean'])
            close(values[0]-values[1<<j],b['single'][k]['mean'])
            close(values[63-(1<<j)]-values[63],b['removed'][k]['mean'])
        close(phi.sum()/720,values[0]-values[63])
    print('Four panels, 64 subsets and 720 orderings verified. Independent decisions',
          fresh['primary_pass'],fresh['secondary']['entropy_pass'],fresh['secondary']['compact_pass'],fresh['both_strata'])
    return rows

def draw(rows):
    ink='#152f45';mid='#4a6479';green='#007d6c';blue='#375fbb';red='#a84525';rule='#d8e2ea';ochre='#ac6715'
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.spines.bottom':False,'text.color':ink,'axes.titlecolor':ink,'xtick.color':mid,
        'ytick.color':mid,'xtick.major.size':0,'ytick.major.size':0,'font.size':11,'font.family':'DejaVu Sans'})
    fig=plt.figure(figsize=(14.4,8.35),facecolor='white')
    fig.text(.048,.931,'When should the reader trust memory?',fontsize=24,weight='bold')
    fig.text(.049,.884,'San Francisco Fed   /   63 new articles   /   86,961 target tokens   /   three paired seeds',color=mid,fontsize=13)
    r,b=rows[-1]
    a=fig.add_axes([.19,.54,.274,.217])
    c=fig.add_axes([.664,.54,.294,.217])
    e=fig.add_axes([.19,.161,.274,.222])
    f=fig.add_axes([.664,.161,.294,.222])
    for x,y,title in ((.049,.8,'A    Lower perplexity on a new publisher'),(.549,.8,'B    Where the gain came from'),
                      (.049,.422,'C    One number carries much of the gain'),(.549,.422,'D    Average contribution across 720 orders')):
        fig.text(x,y,title,size=14.1,weight='bold')
    a.grid(axis='x',color=rule,zorder=0)
    a.set_xlim(21.54,22.98);a.set_ylim(-.65,3.55)
    gap=math.exp(r['levels']['spline8']['token']-b['gap_over_spline']['mean'])
    for i,(v,col) in enumerate([(r['levels']['geometry']['ppl'],green),(gap,blue),
          (r['levels']['spline8']['ppl'],mid),(r['levels']['combined']['ppl'],ink)]):
        a.plot([21.54,v],[i,i],lw=2,color=col,zorder=2)
        a.scatter([v],[i],s=98,marker='D' if i==0 else 'o',c=col,edgecolors='white',zorder=3)
        a.text(v+.064,i,f'{v:.3f}',weight='bold',color=col,va='center')
    a.set_yticks(range(4),['Full reader','Spline + entropy drop','Odds spline','Earlier combined'])
    a.set_xticks([21.6,22,22.4,22.8])
    c.axvline(0,color=ink,lw=1)
    vals=r['geometry_over']['combined']
    c.set_xlim(-35,87);c.set_ylim(-.5,2.5)
    c.set_yticks([0,1,2],['Net','Misses','Hits'])
    for i,(v,col) in enumerate([(vals['mean'],ink),(vals['miss'],red),(vals['hit'],green)]):
        c.barh(i,1000*v,color=col,height=.53)
        c.text((1000*v+2) if v>0 else 2,i,f'{1000*v:+.2f}',ha='left',va='center',color=col,weight='bold',fontsize=11.5)
    c.set_xticks([-20,0,20,40,60,80]);c.set_xlabel('Millinats per total token vs. earlier combined',color=mid)
    e.grid(axis='x',color=rule)
    e.set_xlim(0,52);e.set_ylim(-.65,2.7)
    e.set_yticks([0,1,2],['SF Fed  •  new','DataCite','APNIC'])
    for i,(_,row) in enumerate(rows[1:][::-1]):
        for d,key,col in ((.13,'full_over_spline',green),(-.13,'gap_over_spline',blue)):
            rec=row[key]
            e.plot(1000*np.array(rec['interval']),[i+d]*2,lw=2.2,color=col,zorder=2)
            e.scatter(1000*rec['mean'],i+d,s=80,marker='D' if d>0 else 'o',color=col,edgecolor='white',zorder=3)
        e.text(51,i,f"{100*row['gap_over_spline']['mean']/row['full_over_spline']['mean']:.2f}%",ha='right',va='center',weight='bold',color=blue)
    e.set_xlabel('Gain over odds spline, millinats per token',color=mid)
    e.set_xticks([0,10,20,30,40])
    e.legend(handles=[Line2D([],[],marker=m,label=l,color=k,lw=2) for m,l,k in [('D','Full',green),('o','Entropy drop',blue)]],
        frameon=False,fontsize=10,loc='upper left',bbox_to_anchor=(-.02,1.085),ncol=2)
    keys=['learned_entropy','conditional_tv','native_odds','native_entropy','log_width','outside_entropy']
    f.set_xlim(0,21);f.set_ylim(-.5,5.5)
    f.set_yticks(range(5,-1,-1),['Reader entropy','Disagreement','Native odds','Native entropy','Set size','Outside entropy'])
    f.set_xticks([0,5,10,15,20]);f.set_xlabel('Millinats per token on the new publisher',color=mid)
    for i,k in enumerate(keys):
        val=b['shapley'][k]['mean']*1000
        col=green if i==0 else ochre if i==1 else mid
        f.barh(5-i,val,height=.55,color=col)
        f.text(val+.28,5-i,f'{val:.2f}',va='center',color=col,weight='bold')
    fig.text(.048,.043,'Bars in C show paired 95% intervals by date. Percentages measure the share of the full gain captured by the entropy drop alone.',size=11,color=mid)
    fig.savefig(root.parent/'demo'/'entropy-transfer.png',dpi=145,facecolor='white')

if __name__=='__main__':draw(check())
