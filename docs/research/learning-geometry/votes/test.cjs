'use strict';
// Offline checks using Node's standard library. Run node test.cjs [votes.html] [scores.csv].
const assert=require('node:assert/strict');
const fs=require('node:fs'), path=require('node:path'),vm=require('node:vm');
const read=(n,name)=>fs.readFileSync(process.argv[n]||path.join(__dirname,name),'utf8');
const page=read(2,'../../../demo/votes.html');
assert.doesNotMatch(page,/@@|\.kam-research|\/Users\/|\bPC-\d+|\bsrc=|\bfetch\(|@import|url\(/i);
const scripts=Array.from(page.matchAll(/<script>([\s\S]*?)<\/script>/g));
assert.equal(scripts.length,1);
const clean=page.replace(scripts[0][0],'');
const stack=[];
for(const [s,close,tag] of clean.matchAll(/<(\/?)([A-Za-z]+)\b[^>]*>/g)){
 if(['input','meta','br'].includes(tag)||s.endsWith('/>'))continue;
 if(close)assert.equal(stack.pop(),tag,s);
 else stack.push(tag);
}
assert.deepEqual(stack,[]);
const elements={};
for(const [,id] of clean.matchAll(/\bid="([^"]+)"/g)){
 assert(!Object.hasOwn(elements,id),'Duplicate '+id);
 const attr=clean.match(new RegExp('<[^>]* id="'+id+'"([^>]*)>'))[1];
 elements[id]={value:(attr.match(/value="([^"]+)"/)||['',''])[1],attrs:{},handlers:{},hidden:attr.includes('hidden'),checked:false,
  setAttribute(k,v){this.attrs[k]=v},addEventListener(k,f){this.handlers[k]=f}};
}
elements.answer.value='0';
const urls=new Set();
for(const [,href] of clean.matchAll(/\bhref="([^"]+)"/g)){
 if(href.startsWith('#'))assert(elements[href.slice(1)],href);
 else urls.add(href);
}
assert.deepEqual([...urls].sort(),['decoding.html','https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/votes','index.html']);
for(const [,refs] of clean.matchAll(/(?:aria-labelledby|aria-describedby|\bfor)="([^"]+)"/g))
 for(const id of refs.split(' '))assert(elements[id],id);
const document={getElementById:id=>elements[id],documentElement:{dataset:{}}};
vm.runInNewContext(scripts[0][1],{document},{timeout:2000});
for(const id of ['controls','themebox'])assert(!elements[id].hidden);
function staticDefault(){
 for(const [id,e] of Object.entries(elements)){
  const tag=clean.match(new RegExp('<[^>]* id="'+id+'"([^>]*)>([^<]*)'));
  if(e.textContent!==undefined)assert.equal(tag[2],e.textContent,id);
  for(const [k,v] of Object.entries(e.attrs))assert(tag[1].includes(' '+k+'="'+v+'"'),id+' '+k);
 }
}
staticDefault();
function set(id,x,event='input'){
 if(id==='match')elements[id].checked=x;else elements[id].value=String(x);
 elements[id].handlers[event]();
}
function near(x,y,eps=1e-11){assert(Number.isFinite(x)&&Math.abs(x-y)<=eps,x+' vs '+y+' tol '+eps)}
const num=id=>parseFloat(elements[id].textContent.replace('−','-'));
const P=[.005,.295,.7],votes=[2,1,0];
const q=(a)=>{const d=Math.exp(a/3);const Z=P[0]*d*d+P[1]*d+P[2];return [P[0]*d*d/Z,P[1]*d/Z,P[2]/Z]};
const xy=p=>[30+296*p[0]+148*p[2],29+206*(p[0]+p[1])];
const pair=s=>s.match(/\d+(?:\.\d+)?/g).map(Number);
let tested=0;
for(let a=0;a<=6;a+=.25)for(const raw of [0,.1,2.5,15,34.9,62.7,80]){
 set('match',false,'change');
 set('alpha',a);set('beta',raw);
 for(const matched of [true,false]){
  set('match',matched,'change');
  assert.equal(elements.beta.disabled,matched);
  const T=q(a),b=matched?1-T[2]/P[2]:raw/100;
  const M=P.map((p,i)=>p+b*(votes[i]/3-p));
  if(matched)near(T[2],M[2]);
  near(num('bv'),100*b,.050001);
  near(num('av'),a);
  for(let y=0;y<3;y++){
   set('answer',y,'change');
   assert.equal(elements.word.textContent,['fox','dog','cat'][y]);
   for(const [prefix,prob] of [['m',M],['t',T]]){
    for(let k=0;k<3;k++)near(num(prefix+k),100*prob[k],.050001);
    near(num(prefix+'s'),100*(1-prob[2]),.050001);
    near(num(prefix+'c'),100*prob[0]/(1-prob[2]),.050001);
   }
   const total=Math.log2(M[y])-Math.log2(T[y]);
   const choice=y===2?0:Math.log2(M[y]/(1-M[2]))-Math.log2(T[y]/(1-T[2]));
   near(num('total'),total,.00050001);near(num('choice'),choice,.00050001);near(num('member'),total-choice,.00050001);
   if(matched)near(num('member'),0);
   if(y===2)near(num('choice'),0);
   const readerLogit=Math.log(P[y]/(1-P[y]));
   function negLog(h,mix){const p=1/(1+Math.exp(-readerLogit-h));return -Math.log((1-mix)*p+mix*votes[y]/3)}
   const central=mix=>negLog(.0001,mix)-negLog(-.0001,mix);
   const g=central(b)/central(0);
   near(num('grad'),g*100,.050001);near(num('quick'),g*100,.050001);
   near(parseFloat(elements.kept.attrs.style.slice(6)),g*100,.000006);
   if(y===2)near(num('grad'),100);
   tested++;
  }
  const end=xy(M);
  near(+elements.mixMark.attrs.cx,end[0],.0050001);near(+elements.mixMark.attrs.cy,end[1],.0050001);
  const tilt=pair(elements.tiltPath.attrs.d),mix=pair(elements.mixPath.attrs.d);
  assert.equal(tilt.length,102);assert.equal(mix.length,4);
  for(let i=0;i<51;i++)for(let j=0;j<2;j++)near(tilt[2*i+j],xy(q(i*a/50))[j],.0050001);
  for(let j=0;j<2;j++){
   near(pair(elements.tiltMark.attrs.d)[j],xy(T)[j],.0050001);
   near(mix[j],xy(P)[j],.0050001);near(mix[j+2],end[j],.0050001);
  }
 }
}
set('match',true,'change');elements.reset.handlers.click();
assert(!elements.beta.disabled&&!elements.match.checked);
staticDefault();
for(const theme of ['dark','light','']){
 set('theme',theme,'change');assert.equal(document.documentElement.dataset.theme,theme||undefined);
}
console.log('Validated '+tested+' control states, all curve coordinates, matched totals, gradient finite differences, reset, theme, labels, links and static defaults.');
const lines=read(3,'scores.csv').trim().split(/\r?\n/),fields=lines.shift().split(',');
assert.equal(lines.length,16);
const table=[...clean.matchAll(/<tr data-score="([^"]+)">([\s\S]*?)<\/tr>/g)];
assert.equal(table.length,8);
for(const row of lines){
 const d=Object.fromEntries(row.split(',').map((s,i)=>[fields[i],s]));
 const web=d.family==='Web';
 assert.deepEqual([+d.groups,+d.bytes,+d.tokens,+d.active],web?[128,32768,10920,2823]:[428,102720,34863,8386]);
 const line=table.find(q=>q[1]===d.arm);
 const cells=[...line[2].matchAll(/<td>([^<]+)<\/td>/g)].map(q=>q[1]);
 assert.equal(cells[web?0:2],Math.exp(+d.nll).toFixed(2));
 assert.equal(cells[web?1:3],(+d.bpb).toFixed(5));
 near(Math.exp(+d.nll),+d.ppl);
}
console.log('Verified all 32 displayed perplexity and bits-per-byte values, six-start summaries and denominators.');
const intervals=[...clean.matchAll(/<div class="interval">(.+?)<\/div>/g)];
assert.equal(intervals.length,4);
for(const [,line] of intervals){
 const [l,w,m]=[...line.matchAll(/(?:left|width):([\d.]+)%/g)].map(x=>+x[1]);
 const [point,lo,hi]=line.match(/class="amount">(.+?)<\/span>/)[1].replaceAll('−','-').match(/-?[\d.]+/g).map(Number);
 near(l/12.5-1,lo,.00501);near((l+w)/12.5-1,hi,.00501);near(m/12.5-1,point,.00501);
 assert(0<l&&l<m&&m<l+w&&l+w<100);
 assert.equal(l<12.5,line.includes('vs curves'));
}
console.log('Verified all four interval markers and whether their intervals cross zero.');
