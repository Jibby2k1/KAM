(() => {
  const input = document.getElementById("interaction-frequency");
  const output = document.getElementById("interaction-gain");
  if (!input || !output) return;
  const update = () => {
    const count = Number(input.value);
    const gain = (count / 100) * Math.log(3) - Math.log(2);
    const action = gain > 0 ? "saves" : "costs";
    output.textContent = `At ${count} in 100, the changed forecast ${action} ${Math.abs(gain).toFixed(3)} nats per trial.`;
  };
  input.addEventListener("input", update);
  update();
})();
