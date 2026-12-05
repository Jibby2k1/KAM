(() => {
  const age = document.getElementById("factor-age");
  const slice = document.getElementById("factor-slice");
  const head = document.getElementById("factor-head");
  const placement = document.getElementById("factor-placement");
  const threshold = document.getElementById("factor-cut");
  const play = document.getElementById("factor-play");
  const status = document.getElementById("atlas-status");
  const light = [247, 247, 243];
  const teal = [25, 137, 128];
  const orange = [189, 95, 62];
  const format = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
  let timer = null;

  function heat(value, intensity = 1) {
    const target = value < 0 ? orange : teal;
    const alpha = intensity * Math.min(Math.abs(value), 1);
    return "rgb(" + light.map((channel, i) => Math.round(channel + alpha * (target[i] - channel))).join(",") + ")";
  }

  function draw(canvas, scores) {
    const context = canvas.getContext("2d");
    const size = scores.length;
    const left = 89;
    const top = 23;
    const side = 471;
    const width = side / size;
    context.fillStyle = "#f7f7f3";
    context.fillRect(0, 0, canvas.width, canvas.height);
    for (let row = 0; row < size; row += 1) {
      for (let col = 0; col < size; col += 1) {
        const value = scores[size - row - 1][col];
        context.fillStyle = heat(value);
        const x = Math.round(left + col * width);
        const y = Math.round(top + row * width);
        context.fillRect(x, y, Math.round(left + (col + 1) * width) - x, Math.round(top + (row + 1) * width) - y);
      }
    }
    context.strokeStyle = "#405468";
    context.lineWidth = 1.25;
    context.strokeRect(left, top, side, side);
    context.setLineDash([6, 6]);
    context.beginPath();
    context.moveTo(left + side / 2, top);
    context.lineTo(left + side / 2, top + side);
    context.moveTo(left, top + side / 2);
    context.lineTo(left + side, top + side / 2);
    context.stroke();
    context.setLineDash([]);
    context.fillStyle = "#243548";
    context.font = "22px system-ui";
    context.textAlign = "center";
    context.fillText("Factor 1", left + side / 2, 567);
    for (let i = 0; i < 3; i += 1) {
      context.fillText(["−1.8", "0", "1.8"][i], left + i * side / 2, 526);
    }
    context.textAlign = "right";
    for (let i = 0; i < 3; i += 1) {
      context.fillText(["1.8", "0", "−1.8"][i], left - 7, top + 7 + i * side / 2);
    }
    context.save();
    context.translate(26, top + side / 2);
    context.rotate(-Math.PI / 2);
    context.textAlign = "center";
    context.fillText("Factor 2", 0, 0);
    context.restore();
  }

  function directionRows(row, update) {
    const tbody = document.getElementById("factor-weights");
    tbody.replaceChildren();
    for (const [index, vector] of row.direction.direction_cosines.entries()) {
      const tr = document.createElement("tr");
      const title = document.createElement("th");
      title.scope = "row";
      title.textContent = String(index + 1);
      tr.append(title);
      for (const value of vector) {
        const cell = document.createElement("td");
        cell.textContent = format.format(value);
        cell.style.backgroundColor = heat(value, .55);
        cell.style.color = "#182638";
        tr.append(cell);
      }
      const rms = document.createElement("td");
      const signal = row.direction.unit_score_rms[index];
      rms.textContent = signal < .001 && signal > 0 ? signal.toExponential(1) : format.format(signal);
      tr.append(rms);
      tbody.append(tr);
    }
    document.getElementById("factor-weight-caption").textContent = "Weights at update " + update + ", ranked by score contribution.";
  }

  function show(body) {
    const update = body.ages[Number(age.value)];
    const third = (Number(slice.value) - 4) * .45;
    const row = body.atlas[[placement.value, head.value, update].join(":")];
    const learned = row.score[Number(slice.value)];
    const size = learned.length;
    const truth = Array.from({ length: size }, (_, y) => Array.from({ length: size }, (_, x) => {
      const u = (x - (size - 1) / 2) * .225;
      const v = (y - (size - 1) / 2) * .225;
      return Math.sign(u * v * third);
    }));
    draw(document.getElementById("factor-truth"), truth);
    draw(document.getElementById("factor-score"), learned.map(values => values.map(value => value / 60)));
    document.getElementById("factor-age-text").value = String(update);
    age.setAttribute("aria-valuetext", update + " training updates");
    document.getElementById("factor-slice-text").value = format.format(third);
    status.textContent = "Score RMS " + (row.scale < .001 && row.scale > 0 ? row.scale.toExponential(2) : format.format(row.scale)) + " logits on the full slice cube.";
    const display = row.topology;
    const positive = display["1"][threshold.value];
    const negative = display["-1"][threshold.value];
    function group(name, entry) {
      return name + " has " + entry.active_anchors + " of 4 centers active in " + entry.anchor_components
        + " anchored regions, with " + entry.unanchored_components + " other regions.";
    }
    document.getElementById("factor-connectivity").textContent = group("Candidate +", positive) + " " + group("Candidate −", negative);
    directionRows(row, update);
  }

  function stop() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    play.textContent = "Play training";
  }

  fetch(new URL("media/three-factor-atlas.json", document.baseURI))
    .then(response => {
      if (!response.ok) throw new Error("Unable to read score atlas");
      return response.json();
    })
    .then(body => {
      if (body.study !== "kam-three-factor-query-geometric-atlas-v1") throw new Error("Unexpected atlas data");
      for (const control of [age, slice, head, placement, threshold]) {
        control.addEventListener("input", () => {
          if (control === age) stop();
          show(body);
        });
      }
      play.addEventListener("click", () => {
        if (timer !== null) {
          stop();
          return;
        }
        age.value = "0";
        show(body);
        play.textContent = "Pause training";
        timer = window.setInterval(() => {
          age.value = String(Number(age.value) + 1);
          show(body);
          if (Number(age.value) === body.ages.length - 1) stop();
        }, 920);
      });
      document.getElementById("atlas-controls").hidden = false;
      show(body);
    })
    .catch(() => {
      status.textContent = "The saved checkpoint atlas could not load. The matched training figure remains available below.";
    });
})();
