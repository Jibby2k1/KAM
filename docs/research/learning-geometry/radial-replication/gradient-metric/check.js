const assert=require('node:assert/strict');
const el={};
global.document={getElementById:id=>el[id]??={value:50}};
require('./fisher.js');
let n=0;
for(let j=5;j<=95;j+=5)for(let a=-45;a<=135;a++){
 el['fm-base'].value=j;
 el['fm-angle'].value=a;
 el['fm-angle'].oninput();
 const p=j/100, d=2*Math.cos((a+45)*Math.PI/180);
 const q=1/(1+(1-p)/p*Math.exp(-d));
 const kl=p*Math.log(p/q)+(1-p)*Math.log((1-p)/(1-q));
 const [actual,approx]=el['fm-text'].textContent.match(/[0-9]+\.[0-9]+/g).map(Number);
 assert(Math.abs(actual-kl)<5.01e-6);
 assert(Math.abs(approx-p*(1-p)*d*d/2)<5.01e-6);
 assert(!/undefined|NaN/.test(el['fm-figure'].innerHTML));
 n++;
}
console.log(n,'angle and prior combinations verified.');
