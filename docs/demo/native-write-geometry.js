const lab = document.querySelector("#native-write-explorer");

if (lab) {
  const controls = lab.querySelector(".pullback-controls");
  const slider = lab.querySelector("input");
  const selected = lab.querySelector("output");
  const status = lab.querySelector("[role=status]");
  const plots = [...lab.querySelectorAll("canvas")];

  function draw(canvas, bins, peak, edges, trail) {
    const ctx = canvas.getContext("2d");
    const [x, y, side] = [34, 13, 242];
    const step = side / bins.length;
    ctx.fillStyle = "#f4f7fb";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#8194a6";
    ctx.strokeRect(x, y, side, side);
    ctx.beginPath();
    ctx.moveTo(x + side / 2, y);
    ctx.lineTo(x + side / 2, y + side);
    ctx.moveTo(x, y + side / 2);
    ctx.lineTo(x + side, y + side / 2);
    ctx.stroke();
    bins.forEach((column, i) => column.forEach((count, j) => {
      if (count === null) return;
      const alpha = .17 + .78 * count / peak;
      ctx.fillStyle = `rgba(0, 100, 142, ${alpha})`;
      ctx.fillRect(x + i * step, y + (bins.length - j - 1) * step, step, step);
    }));
    const screen = ([a, b]) => [
      x + side * (a - edges[0]) / (edges.at(-1) - edges[0]),
      y + side * (edges.at(-1) - b) / (edges.at(-1) - edges[0]),
    ];
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, side, side);
    ctx.clip();
    ctx.beginPath();
    trail.map(screen).forEach(([a, b], i) => {
      if (i) ctx.lineTo(a, b);
      else ctx.moveTo(a, b);
    });
    ctx.strokeStyle = "#c45128";
    ctx.lineWidth = 2;
    ctx.stroke();
    const [px, py] = screen(trail.at(-1));
    ctx.beginPath();
    ctx.arc(px, py, 4, 0, 2 * Math.PI);
    ctx.fillStyle = "#c45128";
    ctx.fill();
    ctx.restore();
    ctx.font = "12px system-ui";
    ctx.fillStyle = "#263e54";
    ctx.textAlign = "center";
    ctx.fillText(String(edges[0]), x, y + side + 15);
    ctx.fillText("0", x + side / 2, y + side + 15);
    ctx.fillText(String(edges.at(-1)), x + side, y + side + 15);
    ctx.fillText("First projection axis", x + side / 2, y + side + 32);
    ctx.save();
    ctx.translate(16, y + side / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Second projection axis", 0, 0);
    ctx.restore();
  }

  fetch(new URL("media/native-write-geometry.json", document.baseURI))
    .then((response) => {
      if (!response.ok) throw new Error("Checkpoint geometry unavailable");
      return response.json();
    })
    .then((data) => {
      const fits = Object.values(data.cohorts.unlinked.fits);
      const displayed = data.cohorts.unlinked.fits[data.display.seed].arms;
      const layer = data.layers.indexOf(data.display.layer);
      const lower = data.display.overview_edges.indexOf(-5);
      const upper = data.display.overview_edges.indexOf(5);
      const edges = data.display.overview_edges.slice(lower, upper + 1);
      const peak = Math.max(5, ...data.arms.flatMap((arm) =>
        data.ages.flatMap((age) => displayed[arm][age].overview_density_min_five.flat())));
      function update() {
        const index = Number(slider.value);
        const age = data.ages[index];
        selected.value = age;
        data.arms.forEach((arm, i) => {
          const trail = data.ages.slice(0, index + 1).map((step) => displayed[arm][step].projected_centroid);
          const window = displayed[arm][age].overview_density_min_five.slice(lower, upper)
            .map((row) => row.slice(lower, upper));
          draw(plots[i], window, peak, edges, trail);
        });
        const movement = data.arms.map((arm) =>
          (fits.reduce((total, fit) => total + fit.arms[arm][age].write_displacement[layer], 0) / fits.length).toFixed(3));
        status.textContent = `Update ${age}. Mean write movement from update 64 is ${movement[0]} early-distance units for linear and ${movement[1]} for SiLU, across the three fits.`;
      }
      slider.max = data.ages.length - 1;
      controls.hidden = false;
      slider.addEventListener("input", update);
      update();
    })
    .catch(() => {
      status.textContent = "Use the saved figure for the checkpoint comparison.";
    });
}
