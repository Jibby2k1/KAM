(() => {
  const lab=document.getElementById('placement-lab');
  if (!lab) return;
  const get=k=>lab.querySelector('[data-'+k+']');
  function draw(){
    const angle=Number(get('angle').value);
    const original=Number(get('size').value)/100;
    const scale=get('match').checked?1:original;
    const c=Math.cos(angle*Math.PI/180);
    const s=Math.sin(angle*Math.PI/180);
    const x=215+100*scale*c,y=167-100*scale*s;
    for(const key of ['arrow','distance']){
      get(key).setAttribute('x2',x);get(key).setAttribute('y2',y);
    }
    get('answer').textContent=angle+'°. Energy ratio '+(scale*scale).toFixed(2)+'. Cosine '+c.toFixed(2)+'. Distance between tips '+Math.hypot(scale*c-1,scale*s).toFixed(2)+'.';
  }
  lab.addEventListener('input',draw);
  draw();
})();
