const assert = require('node:assert/strict')
const e={}
global.document={getElementById(id){return e[id]??={value:'73',addEventListener(k,f){this[k]=f}}}}
require('./confidence-midpoint.js')
for (let a of [-.5,.5]){
 e['cm-mode'].value=a<0?'clip':'plain'
 e['cm-mode'].change()
 for(let i=45;i<=100;i++){
  e['cm-freq'].value=String(i);e['cm-freq'].input()
  const scores=[a,1.5,(a+1.5)/2].map(x=>{
   const q=1/(1+Math.exp(-Math.max(.25,x)))
   return -i/100*Math.log(q)-(1-i/100)*Math.log(1-q)
  })
  const gain=(Math.min(...scores.slice(0,2))-scores[2])*1000
  assert(e['cm-read'].textContent.includes((gain>0?'saves ':'costs ')+Math.abs(gain).toFixed(2)))
  const y=+e['cm-view'].innerHTML.match(/cy="([.\d]+)"/)[1]
  assert(y>=35 && y<=244,String(y))
 }
}
console.log('112 frequencies and settings agree with direct binary log loss')
