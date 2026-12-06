(() => {
  const lab = document.querySelector("#support-preserving-lab");
  if (!lab) return;
  const gate = lab.querySelector("input[type=range]");
  const prior = [0.25, 0.15, 0.60];
  const cache = [0.85, 0.15, 0];
  const supportMass = prior[0] + prior[1];

  const render = () => {
    const g = Number(gate.value);
    lab.querySelector("[data-reserve]").textContent = `${Math.round(g * 100)}%`;
    const unrestricted = prior.map((p, i) => (1 - g) * p + g * cache[i]);
    const preserving = prior.map((p, i) =>
      i === 2 ? p : (1 - g) * p + g * supportMass * cache[i]);
    for (const [name, scores] of [["free", unrestricted], ["preserve", preserving]]) {
      scores.forEach((value, i) => {
        const row = lab.querySelector(`[data-mixture="${name}"][data-byte="${i}"]`);
        row.querySelector("meter").value = value;
        row.querySelector("output").textContent = `${(100 * value).toFixed(1)}%`;
      });
    }
  };
  gate.addEventListener("input", render);
  render();
  lab.hidden = false;
})();
