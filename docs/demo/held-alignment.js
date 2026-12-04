(() => {
  "use strict";

  const presets = Object.freeze({
    helpful: [60, .5],
    wrong: [180, .5],
    overshoot: [0, 2.5],
  });
  const tolerance = 1e-12;

  function evaluate(degrees, length) {
    const radians = degrees * Math.PI / 180;
    const x = length * Math.cos(radians);
    const y = length * Math.sin(radians);
    const gain = 2 * x - length ** 2;
    const error = (1 - x) ** 2 + y ** 2;
    const outcome = gain > tolerance ? "helpful"
      : gain >= -tolerance ? (length === 0 ? "none" : "boundary")
      : x <= tolerance ? "wrong" : "overshoot";
    return {x, y, gain, error, outcome};
  }

  function describe(state) {
    const amount = state.error.toFixed(3);
    switch (state.outcome) {
      case "helpful": return `The move ends inside the disk, so the squared error falls from 1 to ${amount}.`;
      case "wrong": return `The move has no positive component toward the target. The squared error rises to ${amount}.`;
      case "overshoot": return `The move points partly toward the target but goes beyond the disk. The squared error rises to ${amount}.`;
      case "none": return "With zero movement, the squared error stays at 1.";
      default: return "The move ends on the boundary. The squared error stays at 1.";
    }
  }

  function draw(ctx, state) {
    const colors = {axis: "#4d6480", disk: "#64d9aa", target: "#eaf6ff", move: "#ffcb70", residual: "#afaafb"};
    const scale = 72;
    const point = (x, y) => [225 + scale * x, 215 - scale * y];
    const origin = point(0, 0);
    const target = point(1, 0);
    const move = point(state.x, state.y);

    function line(from, to, color, width, dash = []) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(...from);
      ctx.lineTo(...to);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    function arrow(from, to, color, width, dash = []) {
      const distance = Math.hypot(to[0] - from[0], to[1] - from[1]);
      if (distance < 1) return;
      const angle = Math.atan2(to[1] - from[1], to[0] - from[0]);
      const size = Math.min(10, distance * .45);
      line(from, to, color, width, dash);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(...to);
      for (const tilt of [-.45, .45]) {
        ctx.lineTo(to[0] - size * Math.cos(angle + tilt), to[1] - size * Math.sin(angle + tilt));
      }
      ctx.closePath();
      ctx.fill();
    }

    function mark(location, color, radius, solid = true) {
      ctx.beginPath();
      ctx.arc(...location, radius, 0, 2 * Math.PI);
      ctx.fillStyle = solid ? color : "#0e192c";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    function label(text, location, color) {
      ctx.font = "19px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = color;
      ctx.fillText(text, ...location);
    }

    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.beginPath();
    ctx.arc(...target, scale, 0, 2 * Math.PI);
    ctx.fillStyle = "rgba(100, 217, 170, .13)";
    ctx.fill();
    ctx.strokeStyle = colors.disk;
    ctx.lineWidth = 2;
    ctx.stroke();
    line(point(-2.7, 0), point(3.05, 0), colors.axis, 1);
    line(point(0, -2.65), point(0, 2.65), colors.axis, 1);
    label("Smaller-error disk", [target[0], target[1] - scale - 14], colors.disk);

    // Separate almost horizontal strokes where they would otherwise cover one another.
    const flat = Math.abs(state.y) < tolerance;
    const elevate = (location, pixels) => [location[0], location[1] + pixels];
    arrow(origin, target, colors.target, 2);
    arrow(elevate(origin, flat ? -6 : 0), elevate(move, flat ? -6 : 0), colors.move, 3);
    arrow(elevate(move, flat ? 7 : 0), elevate(target, flat ? 7 : 0), colors.residual, 2.5, [7, 5]);
    mark(origin, colors.target, 3);
    mark(target, colors.target, 4);
    mark(move, colors.move, 6, false);
    label("Original forecast", [origin[0] - 48, origin[1] + 34], colors.target);
    label("e", [target[0], target[1] + 27], colors.target);
    if (Math.hypot(state.x, state.y) > .08) {
      const x = Math.max(18, Math.min(464, move[0] + (state.x < 0 ? -18 : 15)));
      const y = Math.max(20, Math.min(426, move[1] + (flat ? -14 : 7)));
      label("d", [x, y], colors.move);
    }
  }

  function mount(lab) {
    const angle = lab.querySelector("#held-alignment-angle");
    const length = lab.querySelector("#held-alignment-length");
    const angleValue = lab.querySelector("#held-alignment-angle-value");
    const lengthValue = lab.querySelector("#held-alignment-length-value");
    const gain = lab.querySelector("[data-alignment-gain]");
    const error = lab.querySelector("[data-alignment-error]");
    const status = lab.querySelector("#held-alignment-status");
    const figure = lab.querySelector("[data-alignment-figure]");
    const ctx = figure.querySelector("canvas").getContext("2d");

    function render(announce) {
      const state = evaluate(Number(angle.value), Number(length.value));
      angleValue.textContent = `${angle.value}°`;
      lengthValue.textContent = Number(length.value).toFixed(2);
      angle.setAttribute("aria-valuetext", `${angle.value} degrees`);
      length.setAttribute("aria-valuetext", lengthValue.textContent);
      const magnitude = Math.abs(state.gain).toFixed(3);
      gain.textContent = Number(magnitude) === 0 ? "0.000" : `${state.gain > 0 ? "+" : "−"}${magnitude}`;
      error.textContent = state.error.toFixed(3);
      if (announce) status.textContent = describe(state);
      if (ctx) draw(ctx, state);
    }

    figure.hidden = !ctx;
    if (!ctx) lab.querySelector(".held-alignment-layout").classList.add("without-figure");
    lab.hidden = false;
    for (const slider of [angle, length]) {
      slider.addEventListener("input", () => render(false));
      slider.addEventListener("change", () => render(true));
    }
    for (const button of lab.querySelectorAll("[data-alignment-example]")) {
      button.addEventListener("click", () => {
        const [degrees, moveLength] = presets[button.dataset.alignmentExample];
        angle.value = String(degrees);
        length.value = String(moveLength);
        render(true);
      });
    }
    render(true);
  }

  if (typeof module === "object" && module.exports) module.exports = {evaluate, describe, draw, mount};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-held-alignment]");
    if (lab) mount(lab);
  }
})();
