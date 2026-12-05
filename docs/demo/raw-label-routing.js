const rawRouting = document.querySelector("#raw-routing");

if (rawRouting) {
  const selector = (name) => rawRouting.querySelector(`[name=${name}]`);
  const ageLabels = [0, 64, 256, 1024, 4096];
  const percent = (value) => `${(100 * value).toFixed(1)}%`;

  function updateBody(table, values, rowLabels) {
    const rows = values.map((row, i) => {
      const tr = document.createElement("tr");
      const title = document.createElement("th");
      title.scope = "row";
      title.textContent = rowLabels[i];
      tr.append(title);
      row.forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = percent(value);
        cell.style.setProperty("--attention", `${Math.round(value * 84)}%`);
        tr.append(cell);
      });
      return tr;
    });
    table.tBodies[0].replaceChildren(...rows);
  }

  fetch(new URL("media/raw-label-routing.json", document.baseURI))
    .then((response) => {
      if (!response.ok) throw new Error("Routing data unavailable");
      return response.json();
    })
    .then((data) => {
      function render() {
        const ageIndex = Number(selector("age").value);
        const rows = data[selector("arm").value][selector("labels").value][selector("loss").value];
        const [slots, heads, candidate, gold] = rows[selector("seed").value][ageIndex];
        rawRouting.querySelector("output").value = ageLabels[ageIndex].toLocaleString();
        rawRouting.querySelector("[role=status]").textContent =
          `Final layer attention on value tokens ${percent(candidate)}. Correct token ranked first ${percent(gold)}.`;
        updateBody(rawRouting.querySelector("#raw-slot-grid"), slots, [1, 2, 3, 4]);
        updateBody(rawRouting.querySelector("#raw-role-grid"), heads,
          ["L1 H1", "L1 H2", "L1 H3", "L1 H4", "L2 H1", "L2 H2", "L2 H3", "L2 H4"]);
      }
      rawRouting.querySelector("input").addEventListener("input", render);
      rawRouting.querySelectorAll("select").forEach((control) => control.addEventListener("change", render));
      render();
      rawRouting.hidden = false;
    })
    .catch(() => {
      rawRouting.hidden = true;
    });
}
