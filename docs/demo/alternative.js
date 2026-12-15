(() => {
  const lab=document.getElementById('alternative-lab');
  if (!lab) return;
  const get=k=>lab.querySelector('[data-'+k+']');
  const names=['river','road','forest','valley','bridge'];
  const p=[.46,.24,.15,.10,.05], z=p.map(Math.log);
  const ip=(x,y)=>x.reduce((a,v,i)=>a+p[i]*v*y[i],0);
  const subtract=(x,y)=>x.map((v,i)=>v-y[i]*ip(x,y)/ip(y,y));
  const center=x=>subtract(x,[1,1,1,1,1]);
  const scale=center(z), answer=subtract(center([1,0,0,0,0]),scale);
  function draw(){
    const a=Number(get('amount').value)/100;
    const shape=[0,.18,-.14,.1,-.1];
    const part=[.25,0,0,0,0];
    let x=center(shape.map((v,i)=>v+part[i]+.18*z[i]));
    let y=center(shape.map((v,i)=>-a*v-part[i]-.18*z[i]));
    if(get('hide').checked) {
      x=subtract(subtract(x,scale),answer);
      y=subtract(subtract(y,scale),answer);
    }
    const denom=ip(x,x)+ip(y,y);
    const k=-200*ip(x,y)/denom;
    get('answer').textContent=(Math.abs(k)<.0001?0:k).toFixed(1)+'% cancellation. '+(k>1e-5?'The two changes oppose each other.':k< -1e-5?'The two changes reinforce each other.':'The second change contributes no net opposition.');
    get('numbers').innerHTML=names.map((n,i)=>'<tr><td>'+n+'</td><td>'+Math.round(100*p[i])+'%</td><td>'+x[i].toFixed(3)+'</td><td>'+y[i].toFixed(3)+'</td><td>'+(x[i]+y[i]).toFixed(3)+'</td></tr>').join('');
  }
  lab.addEventListener('input',draw);
  draw();
})();
