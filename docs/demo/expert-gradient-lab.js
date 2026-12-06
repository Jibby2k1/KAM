(function () {
  const lab = document.getElementById("expert-gradient-lab");
  if (!lab) return;

  const fields = ["supports", "distracts"].map((name) => lab.querySelector(`input[name="${name}"]`));
  const outputs = Object.fromEntries(
    Array.from(lab.querySelectorAll("[data-value]"), (node) => [node.dataset.value, node])
  );
  const cap = 0.25;
  const cacheMass = 0.5;
  const candidateWeight = 0.5;

  function update() {
    const [support, distract] = fields.map((input) => Number(input.value) / 100);
    const scoreSlope = (b, hit) =>
      -cap * candidateWeight * (hit - cacheMass) / ((1 - cap) * b + cap * cacheMass);
    const first = scoreSlope(support, 1);
    const second = scoreSlope(distract, 0);
    const mean = (first + second) / 2;
    outputs.supports.textContent = `${Math.round(support * 100)}%`;
    outputs.distracts.textContent = `${Math.round(distract * 100)}%`;
    outputs.first.textContent = first.toFixed(3);
    outputs.second.textContent = second.toFixed(3);
    outputs.mean.textContent = Math.abs(mean) < 0.0005 ? "0.000" : mean.toFixed(3);
    outputs.decision.textContent = Math.abs(mean) < 0.0005
      ? "The two rows cancel."
      : mean < 0
        ? "Increasing the shared score would lower average loss."
        : "Decreasing the shared score would lower average loss.";
  }

  for (const input of fields) input.addEventListener("input", update);
  update();
  lab.hidden = false;
})();
