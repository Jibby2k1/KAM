  const get = s => document.getElementById('rings-'+s);
  if (!get('lab')) return;
  const ctx = get('canvas').getContext('2d');
  if (!ctx) return;
  const N = 360, view = 1.46;
  const pix = x => N*(1+x/view)/2;
  function update() {
    const j = +get('step').value, k = get('optimizer').selectedIndex, b = get('basis').selectedIndex;
    const a = data.coeffs[j][k][b];
    get('update').textContent = String(data.steps[j]);
    function score(x,y) {
      const angle = getMean ? 0 : a[1]*x+a[2]*y+a[4]*(x*x-y*y)+2*a[5]*x*y;
      return angle+a[0]+2*a[3]*(x*x+y*y-1);
    }
    const getMean = get('mean').checked;
    const img = ctx.createImageData(N,N);
    const old = new Float64Array(N);
    for (let i=0;i<N;i++) {
      let left=0;
      for (let h=0;h<N;h++) {
        const z=score(view*((h+.5)*2/N-1),view*(1-(i+.5)*2/N));
        const edge = (i>0 && z*old[h]<0) || (h>0 && z*left<0);
        const t = Math.tanh(z/2), s = Math.abs(t);
        const color = t>0 ? [161,56,13] : [21,83,130];
        const offset = 4*(N*i+h);
        for(let c=0;c<3;c++) img.data[offset+c]=edge ? 28 : 249*(1-s)+s*color[c];
        img.data[offset+3]=255;
        left=z;old[h]=z;
      }
    }
    ctx.putImageData(img,0,0);
    ctx.setLineDash([6,4]);ctx.strokeStyle='#14644a';ctx.lineWidth=2;
    ctx.beginPath();ctx.arc(N/2,N/2,N/(2*view),0,2*Math.PI);ctx.stroke();
    ctx.setLineDash([]);
    if(get('points').checked) for(const [x,y,label] of data.points){
      ctx.beginPath();ctx.arc(pix(x),pix(-y),2.4,0,2*Math.PI);
      ctx.fillStyle=label?'#a1380d':'#155382';ctx.fill();
      ctx.strokeStyle='white';ctx.lineWidth=.6;ctx.stroke();
    }
    let loss=0;
    for(const t of [-1,1]) for(let i=0;i<256;i++) {
      const theta=(i+.5)*Math.PI/128, r=Math.sqrt(1+t/2);
      const z=score(r*Math.cos(theta),r*Math.sin(theta));
      loss+=(Math.log1p(Math.exp(z))-(t>0?.9:.1)*z)/512;
    }
    get('result').textContent='Expected loss around both rings: '+loss.toFixed(5)+' nats. Before averaging: '+data.loss[j][k][b].toFixed(5)+'. Lower is better.';
  }
  for(const id of ['step','optimizer','basis','mean','points'])get(id).addEventListener('input',update);
  get('reset').addEventListener('click',()=>{
    get('step').value=5;get('optimizer').selectedIndex=0;get('basis').selectedIndex=0;
    get('mean').checked=false;get('points').checked=true;update();
  });
  update();get('lab').hidden=false;
})();
