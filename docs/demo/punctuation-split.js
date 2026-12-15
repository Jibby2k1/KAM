(() => {
  const panel = document.getElementById('punctuation-split');
  if (!panel) return;
  const mass = panel.querySelector('#punct-mass');
  const share = panel.querySelector('#comma-share');
  const show = () => {
    const p = Number(mass.value), q = Number(share.value);
    panel.querySelector('output').textContent =
      'Punctuation gets ' + p + '%. The comma takes ' + q +
      '% of that share, giving it ' + (p*q/100).toFixed(2) +
      '% overall. Other punctuation gets ' + (p*(100-q)/100).toFixed(2) +
      '%. Everything else shares ' + (100-p) + '%.';
  };
  mass.addEventListener('input',show);
  share.addEventListener('input',show);
  show();
})();
