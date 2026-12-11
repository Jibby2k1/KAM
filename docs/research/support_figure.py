"""Controlled exchange of forecast components on the two opened publishers."""
from receiver_figures import read, plt, np, Line2D, blue, teal, rust, gray, ink, mute, note, head, OUT
def main():
    records=read('SUPPORT_SPLIT')['scores']
    fig,(a,b)=plt.subplots(1,2,figsize=(12.4,5.65),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.14,right=.97,top=.695,bottom=.22,wspace=.36)
    head(fig,"Where did the change in prediction quality come from?",
         "Use the same words, context and trained weights. Exchange one part of the forecast at a time.")
    a.set_title('Contributions to the total gain',loc='left',fontsize=12,pad=12)
    b.set_title('Use each rule in isolation',loc='left',fontsize=12,pad=12)
    a.set_yticks([0,1,2],['Chance of a hit','Words in memory','Other words'])
    a.set_ylim(2.45,-.6)
    a.axvline(0,c=ink,ls='--',lw=1);a.grid(axis='x',alpha=.16)
    a.set_xlabel('Gain in millinats per target   /   positive helps',labelpad=10,fontsize=10)
    b.set_xlabel('Rule from learned reader',labelpad=8,fontsize=10)
    b.set_ylabel("Perplexity   /   lower is better",labelpad=6,fontsize=10)
    b.grid(axis='y',alpha=.16)
    bounds=[]
    for label,source,color,sign in [('APNIC','apnic',teal,-1),('DataCite','datacite',blue,1)]:
        rec=records[source]
        for j,name in enumerate(('binary','inside','outside')):
            val=rec['effects'][name];x=val['mean']*1e3
            l,h=np.array(val['interval'])*1e3; y=j+sign*.154
            a.errorbar(x,y,xerr=[[abs(x-l)],[abs(h-x)]],capsize=4,lw=1.8,fmt='o',color=color,ms=6)
            a.annotate(f'{x:+.2f}' if abs(x)>.005 else '≈ 0',(h,y),xytext=(7,0),textcoords='offset points',
                       va='center',fontsize=9.2,weight='bold',color=color)
            bounds.extend([l,h])
        vals=[rec['ppl'][k] for k in ('000','100','010','111')]
        pos=np.arange(len(vals))+.12*sign
        b.scatter(pos,vals,color=color,s=40,zorder=4)
        for x,y in zip(pos,vals):
            b.plot([x,x],[vals[0],y],lw=2.2,c=color,alpha=.5)
            b.annotate(f'{y:.2f}',(x,y),xytext=(0,8 if sign<0 else -16),textcoords='offset points',
                       ha='center',color=color,weight='bold',fontsize=9.4)
        b.axhline(vals[0],c=color,alpha=.45,lw=1,ls=':')
    lo=min(0,min(bounds));hi=max(bounds);w=hi-lo
    a.set_xlim(lo-.08*w,hi+.33*w)
    b.margins(x=.13,y=.22)
    b.set_xticks(range(4),['None\n(stock)','Hit chance\nonly','Inside\nonly','All three'],fontsize=9.6)
    fig.legend([Line2D([0],[0],color=c,lw=2,marker='o') for c in [teal,blue]],
               ['APNIC   /   68,510 targets','DataCite   /   36,896 targets'],
               loc="center",bbox_to_anchor=(.5,.78),ncol=2,frameon=False)
    note(fig,'Paired 95% intervals resample publication dates. All effects average three seeds. Dotted lines show normalized stock copying.')
    fig.savefig(OUT/'support-split.png');plt.close(fig)
if __name__=='__main__':
    main()
