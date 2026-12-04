(() => {
  "use strict";

  function geometry(retained, degrees) {
    if (!Number.isFinite(retained) || retained < 0 || retained > 1 ||
        !Number.isFinite(degrees) || degrees < 0 || degrees > 180) {
      throw new RangeError("Use a retained fraction from 0 to 1 and an angle from 0 to 180.");
    }
    const radians = degrees * Math.PI / 180;
    const x = degrees === 90 ? 0 : Math.cos(radians);
    const y = degrees === 0 || degrees === 180 ? 0 : Math.sin(radians);
    return {
      learned: [x, y],
      projected: retained,
      outside: Math.sqrt(1 - retained ** 2),
      gain: retained * x,
      spaceLoss: 1 - retained,
      directionLoss: retained * (1 - x),
    };
  }

  const palette = {axis: "#7e94ad", grid: "#405670", reader: "#6adfc4", learned: "#f8bc7a"};

  function plot(canvas, data, plane) {
    const context = canvas.getContext("2d");
    if (!context) return false;
    const width = canvas.width;
    const height = canvas.height;
    const origin = [width / 2, height * .72];
    const scale = Math.min(width * .36, height * .52);
    const point = ([x, y]) => [origin[0] + x * scale, origin[1] - y * scale];

    function stroke(start, end, color, lineWidth, dashes = []) {
      context.beginPath();
      context.setLineDash(dashes);
      context.moveTo(...start);
      context.lineTo(...end);
      context.strokeStyle = color;
      context.lineWidth = lineWidth;
      context.stroke();
      context.setLineDash([]);
    }

    function arrow(vector, color, dashed = false) {
      if (Math.hypot(...vector) < 1e-9) return;
      const tip = point(vector);
      const bearing = Math.atan2(tip[1] - origin[1], tip[0] - origin[0]);
      stroke(origin, tip, color, 3, dashed ? [6, 4] : []);
      context.beginPath();
      context.moveTo(...tip);
      for (const side of [-1, 1]) {
        context.lineTo(tip[0] - 10 * Math.cos(bearing + side * .48),
                       tip[1] - 10 * Math.sin(bearing + side * .48));
      }
      context.closePath();
      context.fillStyle = color;
      context.fill();
    }

    context.clearRect(0, 0, width, height);
    stroke(point([-1.15, 0]), point([1.15, 0]), palette.axis, 1.5);
    stroke(point([0, -.23]), point([0, 1.12]), palette.axis, 1.5);
    context.beginPath();
    context.arc(...origin, scale, Math.PI, 2 * Math.PI);
    context.strokeStyle = palette.grid;
    context.lineWidth = 1;
    context.stroke();
    if (plane) {
      arrow(data.learned, palette.learned);
    } else if (data.outside > 0 && data.projected > 0) {
      stroke(point([data.projected, 0]), point([data.projected, data.outside]),
             palette.reader, 1.6, [4, 4]);
    }
    if (!plane) arrow([data.projected, data.outside], palette.reader);
    if (plane || data.outside > 0) arrow([data.projected, 0], palette.reader, true);
    return true;
  }

  const format = x => (Math.abs(x) < 5e-9 ? 0 : x).toFixed(2).replace("-", "−");

  function mount(lab) {
    const controls = lab.querySelector("[data-direction-controls]");
    const retained = controls.querySelector("#write-span-fraction");
    const angle = controls.querySelector("#write-ray-angle");
    const outputs = {};
    for (const name of ["retained", "angle", "span", "gain", "space", "direction"]) {
      outputs[name] = lab.querySelectorAll("[data-direction-value=" + name + "]");
    }
    const views = lab.querySelectorAll("[data-direction-view]");
    const status = lab.querySelector("[data-direction-status]");

    function render() {
      const fraction = Number(retained.value);
      const degrees = Number(angle.value);
      const data = geometry(fraction, degrees);
      for (const output of outputs.retained) output.textContent = format(fraction);
      for (const output of outputs.angle) output.textContent = degrees + "°";
      for (const output of outputs.span) output.textContent = format(data.projected);
      for (const output of outputs.gain) output.textContent = format(data.gain);
      for (const output of outputs.space) output.textContent = format(data.spaceLoss);
      for (const output of outputs.direction) output.textContent = format(data.directionLoss);
      retained.setAttribute("aria-valuetext", Math.round(100 * fraction) + " percent of the reader gradient");
      angle.setAttribute("aria-valuetext", degrees + " degrees");
      for (const view of views) {
        view.hidden = !plot(view.querySelector("canvas"), data, view.dataset.directionView === "plane");
      }
      status.textContent = data.projected === 0 ?
        "The reader gradient is perpendicular to the write plane. Every direction in the plane has zero local gain." :
        "The best write in the plane gains " + format(data.projected) + ". The chosen write gains " + format(data.gain) + ".";
    }

    retained.addEventListener("input", render);
    angle.addEventListener("input", render);
    controls.querySelector("[data-direction-example]").addEventListener("click", () => {
      retained.value = ".60";
      angle.value = "60";
      render();
    });
    render();
    controls.hidden = false;
  }

  function rmsDoseReadout(dose) {
    const retained = 1 / Math.hypot(1, dose);
    return {linear: dose, normalized: dose * retained, retained};
  }

  function mountRmsDose(lab) {
    const controls = lab.querySelector("[data-rms-dose-controls]");
    const input = controls.querySelector("input");
    const doseOutput = lab.querySelector("[data-rms-dose-value]");
    const linearOutput = lab.querySelector("[data-rms-linear]");
    const normalizedOutput = lab.querySelector("[data-rms-normalized]");
    const retained = lab.querySelector("[data-rms-retained]");
    const status = lab.querySelector("[data-rms-dose-status]");

    function render() {
      const dose = Number(input.value);
      const result = rmsDoseReadout(dose);
      doseOutput.textContent = format(dose);
      linearOutput.textContent = format(result.linear);
      normalizedOutput.textContent = format(result.normalized);
      retained.value = result.retained;
      status.textContent = "The reader keeps " + (100 * result.retained).toFixed(1) + "% of the starting slope.";
    }

    input.addEventListener("input", render);
    render();
    controls.hidden = false;
  }

  if (typeof module === "object" && module.exports) module.exports = {geometry, rmsDoseReadout};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-write-direction]");
    if (lab) mount(lab);
    const rmsDose = document.querySelector("[data-rms-dose]");
    if (rmsDose) mountRmsDose(rmsDose);
  }
})();
