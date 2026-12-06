(function () {
  const lab = document.getElementById("retained-record-lab");
  if (!lab) return;

  const select = lab.querySelector("select");
  const outputs = Object.fromEntries(
    Array.from(lab.querySelectorAll("[data-value]"), (node) => [node.dataset.value, node])
  );
  const records = [
    { first: "red", second: "bird", prior: 0.5 },
    { first: "red", second: "boat", prior: 0.2 },
    { first: "blue", second: "ship", prior: 0.3 },
  ];
  const percent = (v) => `${(v * 100).toFixed(1)}%`;

  function update() {
    const first = select.value;
    const possible = records.filter((row) => row.first === first);
    const mass = possible.reduce((sum, row) => sum + row.prior, 0);
    outputs.compatible.textContent = percent(mass);
    for (const row of records) {
      const posterior = row.first === first ? row.prior / mass : 0;
      outputs[row.second].textContent = percent(posterior);
    }
  }

  select.addEventListener("change", update);
  update();
  lab.hidden = false;
})();
