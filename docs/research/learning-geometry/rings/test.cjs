const fs=require('fs'),assert=require('node:assert/strict'),P=require('path');
const D=JSON.parse(fs.readFileSync(P.join(__dirname,'demo.json')));
const elements={};
const canvas=new Proxy({createImageData:n=>({data:new Uint8ClampedArray(n*n*4)})},{get:(o,k)=>o[k]||(()=>{})});
for (const [,id] of fs.readFileSync(P.join(__dirname,'section.html'),'utf8').matchAll(/id="rings-([^"]+)"/g)){
 elements[id]={value:5,selectedIndex:0,checked:false,addEventListener(k,f){this[k]=f;},getContext(){return canvas;}};
}
global.document={getElementById:k=>elements[k.slice(6)]};
require('./rings.js');
elements.reset.click();
for(let i=0;i<8;i++)for(let k=0;k<3;k++)for(let b=0;b<4;b++){
 elements.step.value=i;elements.optimizer.selectedIndex=k;elements.basis.selectedIndex=b;
 for(const mean of [false,true]){
  elements.mean.checked=mean;elements.step.input();
  const raw=D.loss[i][k][b],loss=Number(elements.result.textContent.match(/[0-9]+\.[0-9]+/)[0]);
  assert(mean ? loss<=raw+5.1e-6 : Math.abs(loss-raw)<5.1e-6);
 }
}
console.log('192 checkpoint, optimizer, basis and projection states agree.');
