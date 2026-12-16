(() => {
  const gate = document.getElementById("memory-g");
  const out = document.getElementById("memory-out");
  function update() {
    const g = Number(gate.value);
    const bonus = c => (c ** (1 - g)).toFixed(2);
    out.textContent = `At g = ${g.toFixed(2)}, one match earns ${bonus(1)}, two earn ${bonus(2)} and four earn ${bonus(4)}.`;
  }
  gate.addEventListener("input", update);
  update();
})();
