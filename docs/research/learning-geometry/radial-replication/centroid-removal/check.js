const assert=require('node:assert/strict');
const el={};
global.document={getElementById:id=>el[id]??={selectedIndex:0,value:0}};
require('./centroid.js');
const data=require('node:fs').readFileSync('curves.csv','utf8').trim().split('\n').slice(1).map(r=>r.split(','));
for(let m=0;m<2;m++) for(let f=0;f<=20;f++){
 el['centroid-model'].selectedIndex=m;
 el['centroid-fraction'].value=f;
 el['centroid-fraction'].oninput();
 const svg=el['centroid-plot'].innerHTML;
 assert(!/NaN|undefined/.test(svg));
 for(let j=0;j<5;j++){
  const r=data[m*105+j*21+f];
  assert(svg.includes((+r[3]).toFixed(3)));
  assert(svg.includes((+r[4]*100).toFixed(1)+'%'));
  if(f===20)assert.equal(+r[3],0);
 }
}
console.log('Verified 42 model/slider settings and 210 source values.');
