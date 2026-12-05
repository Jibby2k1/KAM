const lab = document.querySelector("#pretraining-state");

if (lab) {
  const slider = lab.querySelector("input");
  const shown = lab.querySelector("output");
  const status = lab.querySelector("[role=status]");
  const panels = [...lab.querySelectorAll("canvas")];

  function plot(canvas, coordinates, age, transition) {
    const ctx = canvas.getContext("2d");
    const [w, h] = [canvas.width, canvas.height];
    const [lowX, highX] = [Math.min(...coordinates.map(([x]) => x)), Math.max(...coordinates.map(([x]) => x))];
    const [lowY, highY] = [Math.min(...coordinates.map(([, y]) => y)), Math.max(...coordinates.map(([, y]) => y))];
    const scale = Math.min((w - 36) / (highX - lowX || 1), (h - 44) / (highY - lowY || 1));
    const point = ([x, y]) => [w / 2 + scale * (x - (lowX + highX) / 2), (h - 10) / 2 - scale * (y - (lowY + highY) / 2)];
    ctx.fillStyle = "#f5f8fa";
    ctx.fillRect(0, 0, w, h);
    function line(path, color, width) {
      ctx.beginPath();
      path.forEach((xy, i) => {
        if (i) ctx.lineTo(...point(xy));
        else ctx.moveTo(...point(xy));
      });
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
    line(coordinates, "#d8e2e8", 1);
    line(coordinates.slice(0, age + 1), "#007d87", 1.7);
    if (age >= transition) {
      const [x, y] = point(coordinates[transition]);
      ctx.strokeStyle = "#a65332";
      ctx.strokeRect(x - 3, y - 3, 6, 6);
    }
    ctx.beginPath();
    ctx.arc(...point(coordinates[age]), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#c45128";
    ctx.fill();
    ctx.fillStyle = "#4a6274";
    ctx.font = "11px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("First state projection", w / 2, h - 7);
  }

  fetch(new URL("media/recurrent-pilot-state.json", document.baseURI))
    .then((response) => {
      if (!response.ok) throw new Error("State archive unavailable");
      return response.json();
    })
    .then((data) => {
      const models = ["dot", "kam", "gru"];
      slider.max = data.probability.length - 1;
      function update() {
        const step = Number(slider.value);
        shown.value = step;
        panels.forEach((canvas, i) => plot(canvas, data.arms[models[i]].coordinates, step, data.switch));
        status.textContent = `Transition ${step}. The prefix-only Bayesian reference puts ${(100 * data.probability[step]).toFixed(0)}% probability on a rule change having occurred.`;
      }
      slider.addEventListener("input", update);
      lab.hidden = false;
      update();
    })
    .catch(() => {
      lab.hidden = true;
    });
}
