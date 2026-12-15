(() => {
  const lab = document.getElementById('tracking-demo');
  if (!lab) return;
  const select = k => lab.querySelector('[data-' + k + ']');
  function draw() {
    const rate = Number(select('rate').value)/100;
    const count = Number(select('steps').value);
    let gap = 0;
    for(let j=0;j<count;j++) {
      const w = select('ramp').checked ? (j+1)/20 : 1;
      gap += rate*(w-gap);
    }
    const last = select('ramp').checked ? count/20 : 1;
    select('read').textContent = 'Step ' + count + ' at rate ' + rate.toFixed(2) + '. The branch adds ' + last.toFixed(3) + '. The rest offsets ' + gap.toFixed(3) + '. Net change +' + (last-gap).toFixed(3) + '.';
    select('host').style.left = (50-48*gap)+'%';
    select('host').style.width = (48*gap)+'%';
    select('extra').style.width = (48*last)+'%';
    select('sum').style.width = (48*(last-gap))+'%';
  }
  lab.addEventListener('input',draw);
  draw();
})();
