const recordLab = document.querySelector("#record-affinity");

if (recordLab) {
  const model = recordLab.querySelector("select");
  const checkpoint = recordLab.querySelector("input");
  const displayed = recordLab.querySelector("output");
  const status = recordLab.querySelector("[role=status]");
  const canvases = [...recordLab.querySelectorAll("canvas")];

  function draw(canvas, entries) {
    const ctx = canvas.getContext("2d");
    const size = 24;
    const margin = 18;
    const scale = (canvas.width - margin - 4) / size;
    ctx.fillStyle = "#f6f8fb";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    entries.forEach((value, index) => {
      const amount = Math.abs(value) / 100;
      const color = value < 0 ? [38, 84, 156] : [176, 37, 66];
      const shade = color.map((channel) => Math.round(245 + (channel - 245) * amount));
      ctx.fillStyle = `rgb(${shade.join(",")})`;
      const row = Math.floor(index / size);
      const col = index % size;
      ctx.fillRect(margin + col * scale, 4 + (size - 1 - row) * scale, scale + .2, scale + .2);
    });
    ctx.fillStyle = "#334960";
    ctx.font = "10px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("Record symbol", margin + (size * scale) / 2, canvas.height - 4);
    ctx.save();
    ctx.translate(9, 4 + (size * scale) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Query symbol", 0, 0);
    ctx.restore();
  }

  fetch(new URL("media/record-affinity.json", document.baseURI))
    .then((response) => {
      if (!response.ok) throw new Error("Affinity archive unavailable");
      return response.json();
    })
    .then((data) => {
      checkpoint.max = data.ages.length - 1;
      function render() {
        const i = Number(checkpoint.value);
        const form = data.models[model.value];
        displayed.value = data.ages[i];
        [form.answer.maps[i], form.aux.maps[i]].flat().forEach((values, j) => {
          draw(canvases[j], values);
        });
        const percent = (v) => `${(100 * v).toFixed(1)}%`;
        status.textContent = `Correct row at ${data.ages[i]} updates, averaged over three fits. Answer loss only ${percent(form.answer.address[i])}. With address loss ${percent(form.aux.address[i])}.`;
      }
      checkpoint.addEventListener("input", render);
      model.addEventListener("change", render);
      render();
      recordLab.hidden = false;
    })
    .catch(() => {
      recordLab.hidden = true;
    });
}
