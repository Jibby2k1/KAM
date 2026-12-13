(() => {
  const input = document.getElementById('repeat-weight');
  const cells = document.querySelectorAll('#repeat-grid td');
  const fmt = n => n.toFixed(2).replace('-', '−');
  function display() {
    const t = input.valueAsNumber / 100;
    const losses = [[1,2-t],[1+t,2],[2,1+t],[2-t,1]];
    const [aa,ab,ba,bb] = losses;
    const r = (ba[0]-aa[0]+ab[1]-bb[1])/2;
    const c = (ba[1]-aa[1]+ab[0]-bb[0])/2;
    const first = (r-c)/2, interaction = (r+c)/2;
    losses.flat().forEach((v,i) => {
      cells[i].textContent = fmt(v);
      cells[i].style.backgroundColor = 'rgba(29,146,154,' + (.04+.25*(2-v)) + ')';
    });
    document.getElementById('repeat-result').textContent =
      'Final lesson advantage '+fmt(r)+' · Other lesson advantage '+fmt(c);
    document.getElementById('repeat-first').style.width = 100*first+'%';
    document.getElementById('repeat-parts').textContent =
      'Blue · first lesson '+fmt(first)+'. Orange · interaction '+fmt(interaction)+'.';
  }
  input.addEventListener('input',display);
  display();
})();
