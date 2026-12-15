(() => {
  const rows = [[0,0.02,7.801,0],[32,5.96,5.734,0],[128,66.46,1.365,.069],[256,74.72,.512,.378],[512,75,.374,.608]];
  const slider = document.getElementById('uncertainty-step');
  function show() {
    const [step,acc,loss,gap] = rows[Number(slider.value)];
    slider.setAttribute('aria-valuetext', step + ' updates');
    document.getElementById('uncertainty-summary').textContent =
      step + ' updates · ' + acc.toFixed(2) + '% correct · ' + loss.toFixed(3) + ' nats per target · ' + gap.toFixed(3) + ' nats between the two groups';
    document.getElementById('uncertainty-progress').value = gap;
  }
  slider.addEventListener('input', show);
  show();
})();
