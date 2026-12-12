"""Render a 36-second silent explainer with the same dependencies as cue_film.py.
Run python forecast_film.py in docs/research. --preview writes six frames to --out.
"""
import argparse
import json
from pathlib import Path
from subprocess import Popen,PIPE
from cue_film import (Canvas,W,H,FPS,FAINT,MUTED,BLUE,CYAN,GOLD,INK,BG,ease,Image)
HERE=Path(__file__).resolve().parent
LENGTH=36
RUST='#ff967e'
R=json.loads((HERE/'BLEND.json').read_bytes())['panels']['date']
D=json.loads((HERE/'DECODER_TEACHER_RESULTS.json').read_bytes())['paired_decomposition']
S=[('diagnostic','Web'),('apnic','APNIC'),('datacite','DataCite')]
T=R['tests']
A=T['H-L']['token']['mean']
B=T['H-P']['token']['mean']
J=1000*R['geometry']['H']['bonus']['mean']
assert abs(J-abs(A-B)/2-min(A,B))<1e-9
CAPS=[
 (0,'The decoder predicts the next word. A second source can copy older words.'),
 (4,'Two gates see the same words, but use different clues to decide when to copy.'),
 (8,'We averaged their probabilities on 85 new lessons. Both gates lost to the blend.'),
 (12,'The gain over the better gate is the bonus minus half the gap between the gates.'),
 (16,'What happens when the next word is missing from memory?'),
 (20,'Those misses account for almost the entire gain over Peak.'),
 (24,'In a separate test we used the blend to teach a decoder, then removed memory.'),
 (28,'Compared with self-teaching, the student predicts group membership better.'),
 (32,'It loses more on the word within that group. Self-teaching wins overall.')]
def slide(c,t):
    def text(x,y,s,sz=25,cl=INK,bold=False,align='lm'):
        c.text(x,y,s,sz,cl,'-Bold' if bold else '',align)
    def node(x,y,title,sub,color):
        c.dot(x,y,13,color)
        text(x+31,y-17,title,29,color,True)
        text(x+31,y+21,sub,22,MUTED)
    if t<8:
        text(64,125,'How much should we trust memory?',45,INK,True)
        for y,k,note,col in [(246,'Decoder','Recent context',BLUE),(475,'Memory','Older words',GOLD)]:
            node(85,y,k,note,col)
            u=ease(t,0,2)
            c.line([(324,y),(324+140*u,y+(360-y)*u)],col,4)
        if t>=2:
            node(466,360,'Gate','Copy share',CYAN)
            for j,(k,sub,col) in enumerate([('Learned','Entropy and disagreement',BLUE),('Peak','Largest vote and concentration',GOLD)]):
                y=246+229*j
                u=ease(t,2.1+j*.4,4+j*.4)
                c.line([(700,360),(700+112*u,360+(y-360)*u)],col,4)
                if u==1:node(812,y,k,sub,col)
        text(64,566,'The experiment changes how the gate reads the evidence.',26,MUTED)
    elif t<16:
        text(64,119,'When does a blend beat both?',44,INK,True)
        text(64,178,'Programming Historian    /    119,083 predictions per seed    /    log score in millinats per token',22,MUTED)
        items=[('Bonus over the average score',J,CYAN),('Cost to catch the better gate',abs(A-B)/2,GOLD),('Gain over the better gate',min(A,B),CYAN)]
        for i,(label,x,col) in enumerate(items):
            y=276+104*i
            text(64,y,label,24,INK,i==2)
            c.line([(501,y),(1070,y)],FAINT,24)
            u=ease(t,8.1+1.1*i,9.6+1.1*i)
            c.line([(501,y),(501+140*x*u,y)],col,24)
            if u==1:text(1192,y,f'{x:.3f}',31,col,True,'rm')
        text(501,568,'3.958  −  0.558  =  3.400',31,INK,True)
    elif t<24:
        text(64,119,'Where did the gain come from?',44,INK,True)
        text(64,177,'Blend compared with Peak    /    both contributions use the same total token count',23,MUTED)
        for j,(field,label,col) in enumerate([('hit','Word in memory',BLUE),('miss','Word absent',CYAN)]):
            y=300+j*142
            x=T['H-P'][field]['mean']
            u=ease(t,16.3+j*1.5,18.1+j*1.5)
            text(64,y,label,28,col,True)
            n=(R['hits'] if not j else R['targets']-R['hits'])
            text(64,y+44,f'{n:,} predictions',23,MUTED)
            c.line([(407,y),(1041,y)],FAINT,24)
            c.line([(407,y),(407+185*x*u,y)],col,24)
            if u==1:text(1196,y,f'+{x:.3f}',32,col,True,'rm')
        text(64,566,'Contributions to the reduction in loss, in millinats per token',24,MUTED)
    else:
        text(64,115,'Can the decoder keep the benefit?',44,INK,True)
        text(64,174,'Memory teacher vs frozen self    /    decoder alone after 128 updates    /    earlier panels',23,MUTED)
        text(327,243,'Word within group',23,RUST,True)
        text(739,243,'Group',23,CYAN,True)
        text(1108,243,'Total',23,INK,True)
        c.line([(725,274),(725,525)],MUTED)
        for i,(role,name) in enumerate(S):
            row=D[role]['half_vs_self']
            y=323+i*83
            text(64,y,name,27,INK,True)
            for j,(k,col) in enumerate([('event',CYAN),('conditional',RUST)]):
                x=row[k]['gain']
                u=ease(t,24.25+j*4+.25*i,26.6+j*4+.25*i)
                if u>0:c.line([(725,y),(725+130*x*u,y)],col,26)
                if u==1:text(725+130*x+(16 if j==0 else -16),y,f'{x:+.2f}',24,col,True,'lm' if j==0 else 'rm')
            if t>=31.5:text(1194,y,f"{row['loss']['gain']:+.2f}",29,INK,True,'rm')
        text(64,565,'Positive favors the memory teacher. The two groups are words inside and outside memory.',22,MUTED)
def frame(t):
    c=Canvas()
    slide(c,t)
    c.text(64,44,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',19,CYAN,'-Bold')
    chapter=['THE GATE','THE BLEND','THE EVIDENCE','THE STUDENT'][min(int(t//8),3)]
    c.text(1214,44,chapter,19,MUTED,'-Bold','rm')
    c.line([(64,615),(1216,615)],FAINT)
    c.line([(64,615),(64+1152*t/LENGTH,615)],CYAN,3)
    c.text(640,665,CAPS[int(t//4)][1],25,INK,'','mm')
    return c.im.resize((W,H),Image.Resampling.LANCZOS)
def main(out,preview):
    out.mkdir(parents=True,exist_ok=True)
    if preview:
        grid=Image.new('RGB',(W,H*3//2))
        for i,t in enumerate([5,12,15,21,28,34]):
            grid.paste(frame(t).resize((W//2,H//2)),(i%2*W//2,i//2*H//2))
        grid.save(out/'review.png')
        return
    frame(15).save(out/'forecast-poster.png')
    description=['# Can a better forecast teach a better model?', '',
       'Silent film · 36 seconds · All gains are in millinats per total next-token prediction.', '']
    description.extend(f'**00:{t:02d}** {line}\n' for t,line in CAPS)
    description.extend(['The blend gained 3.400 over Peak on Programming Historian, with 3.392 coming from misses. '
       'The second experiment compares two teachers on three previously examined panels. '
       'The memory student lost 2.524, 2.035 and 1.715 against self-teaching on Web, APNIC and DataCite. '
       'All scores are averaged across three training seeds.'])
    (out/'forecast-transcript.md').write_text('\n'.join(description)+'\n')
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','16',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(out/'forecast.mp4')]
    with Popen(cmd,stdin=PIPE) as proc:
        for i in range(LENGTH*FPS):proc.stdin.write(frame(i/FPS).tobytes())
    assert proc.returncode==0
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--out',type=Path,default=HERE.parent/'demo/media')
    a=p.parse_args()
    main(a.out,a.preview)
