(() => {
  const slider = document.getElementById("motion-spread");
  const output = document.getElementById("motion-cost");
  function render() {
    const distance = Number(slider.value);
    const p = (50 - distance) / 100;
    const averageLoss = -(Math.log(p) + Math.log(1 - p)) / 2;
    output.textContent = `${50 - distance}% and ${50 + distance}%. Random choice costs ${averageLoss.toFixed(3)} nats on average. Pooling costs ${Math.LN2.toFixed(3)}. Disagreement adds ${(averageLoss - Math.LN2).toFixed(3)} nats.`;
  }
  slider.addEventListener("input", render);
  render();
})();
