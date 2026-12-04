(() => {
  "use strict";

  const initial = Object.freeze([
    [-2.25, -.95], [-1.54, -1.29], [-1.94, -.05], [-.65, -.56], [-.88, .45],
    [.95, .92], [1.58, .47], [1.77, 1.41], [2.35, .68], [.39, 1.55],
  ].map(Object.freeze));
  const count = 2;
  const fit = Object.freeze([0, 2, 4, 6, 8]);
  const held = Object.freeze([1, 3, 5, 7, 9]);
  const distance = ([x, y], [u, v]) => Math.hypot(x - u, y - v) / Math.SQRT2;
  const sum = values => values.reduce((total, value) => total + value, 0);

  function transform(mode, percentage) {
    if ((mode !== "common" && mode !== "stretch") || !Number.isInteger(percentage) || percentage < 0 || percentage > 100) {
      throw new RangeError("Choose a known movement and an integer percentage from 0 through 100.");
    }
    const t = percentage / 100;
    const scale = 1 + .18 * t;
    const horizontal = mode === "stretch" ? 1 + .55 * t : 1;
    const vertical = mode === "stretch" ? 1 - .48 * t : 1;
    const cosine = Math.cos(.5 * t);
    const sine = Math.sin(.5 * t);
    return initial.map(([x, y]) => {
      const u = scale * horizontal * x;
      const v = scale * vertical * y;
      return [cosine * u - sine * v + .78 * t, sine * u + cosine * v - .30 * t];
    });
  }

  function neighborWeights(points) {
    return points.map((point, index) => {
      const gaps = points.map((other, j) => j === index ? Infinity : distance(point, other));
      const cutoff = gaps.slice().sort((a, b) => a - b)[count - 1];
      const strictlyCloser = gaps.filter(value => value < cutoff).length;
      const tied = gaps.filter(value => value === cutoff).length;
      return gaps.map(value => value < cutoff ? 1 : value === cutoff ? (count - strictlyCloser) / tied : 0);
    });
  }

  function pairDistances(points, subset) {
    return subset.flatMap((a, index) => subset.slice(index + 1).map(b => distance(points[a], points[b])));
  }

  function summarize(mode, percentage) {
    const moved = transform(mode, percentage);
    const originalNeighbors = neighborWeights(initial);
    const movedNeighbors = neighborWeights(moved);
    const overlap = sum(originalNeighbors.map((row, index) => sum(row.map((weight, other) =>
      Math.min(weight, movedNeighbors[index][other])))));
    const oldFit = pairDistances(initial, fit);
    const newFit = pairDistances(moved, fit);
    const scale = sum(oldFit.map((value, index) => value * newFit[index])) / sum(oldFit.map(value => value ** 2));
    const oldHeld = pairDistances(initial, held);
    const newHeld = pairDistances(moved, held);
    const strain = Math.sqrt(sum(newHeld.map((value, index) => (value - scale * oldHeld[index]) ** 2)) /
      sum(newHeld.map(value => value ** 2)));
    return {moved, motion: Math.sqrt(sum(initial.map((point, index) => distance(moved[index], point) ** 2)) /
      initial.length), retention: overlap / (count * initial.length), scale, strain};
  }

  function draw(canvas, moved) {
    const ctx = canvas.getContext("2d");
    if (!ctx) return false;
    const width = canvas.width;
    const height = canvas.height;
    const unit = Math.min(width / 11, height / 7);
    const originX = width * .47;
    const originY = height * .47;
    const screen = ([x, y]) => [originX + unit * x, originY - unit * y];
    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#33475c";
    ctx.beginPath();
    ctx.moveTo(22, originY);
    ctx.lineTo(width - 22, originY);
    ctx.moveTo(originX, 18);
    ctx.lineTo(originX, height - 18);
    ctx.stroke();

    function marker(point, index, radius, filled) {
      const [x, y] = screen(point);
      ctx.beginPath();
      if (fit.includes(index)) ctx.arc(x, y, radius, 0, 2 * Math.PI);
      else ctx.rect(x - radius, y - radius, 2 * radius, 2 * radius);
      if (filled) ctx.fill();
      else ctx.stroke();
    }

    initial.forEach((point, index) => {
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#576e86";
      ctx.beginPath();
      ctx.moveTo(...screen(point));
      ctx.lineTo(...screen(moved[index]));
      ctx.stroke();
    });
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = "#c1d4e8";
    initial.forEach((point, index) => marker(point, index, 8, false));
    ctx.fillStyle = "#62e5c5";
    moved.forEach((point, index) => marker(point, index, 5, true));
    return true;
  }

  const format = values => ({motion: values.motion.toFixed(2), retention: `${(100 * values.retention).toFixed(0)}%`,
    scale: `${values.scale.toFixed(2)}×`, strain: `${(100 * values.strain).toFixed(1)}%`});
  function message(mode, percentage, values) {
    const motion = mode === "common" ? "common motion" : "uneven stretch";
    return `At ${percentage}% ${motion}, the points move ${values.motion} RMS units, retain ${values.retention} of neighbors, and have ${values.strain} held distance strain.`;
  }

  function mount(lab) {
    const controls = lab.querySelector("[data-held-profile-controls]");
    const buttons = [...controls.querySelectorAll("[data-held-profile-mode]")];
    const slider = controls.querySelector("#held-profile-amount");
    const amount = controls.querySelector("[data-held-profile-amount]");
    const layout = lab.querySelector("[data-held-profile-layout]");
    const picture = layout.querySelector("[data-held-profile-picture]");
    const canvas = picture.querySelector("canvas");
    const status = lab.querySelector("[data-held-profile-status]");
    const fields = Object.fromEntries(["motion", "retention", "scale", "strain"].map(key =>
      [key, lab.querySelector(`[data-held-profile-${key}]`)]));
    let mode = "common";

    function render() {
      const percentage = Number(slider.value);
      const result = summarize(mode, percentage);
      const values = format(result);
      amount.textContent = `${percentage}%`;
      slider.setAttribute("aria-valuetext", `${percentage} percent`);
      for (const key of Object.keys(fields)) fields[key].textContent = values[key];
      for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.heldProfileMode === mode));
      picture.hidden = !draw(canvas, result.moved);
      layout.classList.toggle("geometry-layout", !picture.hidden);
      status.textContent = message(mode, percentage, values);
    }

    for (const button of buttons) button.addEventListener("click", () => {
      mode = button.dataset.heldProfileMode;
      render();
    });
    slider.addEventListener("input", render);
    render();
    controls.hidden = false;
  }

  if (typeof module === "object" && module.exports) module.exports = {initial, fit, held, distance, neighborWeights,
    pairDistances, summarize, format, message};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-held-profile-geometry]");
    if (lab) mount(lab);
  }
})();
