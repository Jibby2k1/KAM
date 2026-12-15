const assert = require('node:assert/strict')
const elements = {}
global.document = { getElementById(id) {
  return elements[id] ??= { value:'100', addEventListener(key, cb){this[key]=cb}, setAttribute(key,val){this[key]=val} }
}}
require('./rank-switch.js')
const slider=elements['rs-slide']
for(let i=25;i<=150;i++){
 slider.value=String(i);slider.input()
 const b=i/100
 const mass=.36**b
 const p=.4*mass/(mass+2043*(.04/2043)**b)
 const widths=Array.from(elements['rs-chart'].innerHTML.matchAll(/width="([\d.]+)"/g),m=>+m[1]/875).filter((_,k)=>k%2)
 assert.equal(widths.length,4)
 assert(Math.abs(widths[2]-p)<1e-13)
 assert(Math.abs(widths[3]+p-.4)<1e-13)
 assert.equal(elements['rs-result'].textContent.startsWith('New C'),p>.31)
}
elements['rs-reset'].click()
assert.equal(slider.value,'100')
console.log('126 slider settings and reset verified. Crossing',Math.log((.4/.31-1)/2043)/Math.log(1/18387))
