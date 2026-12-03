function initGeometry() {
  const keys=[{x:-1.55,y:.85,c:'#ffb19a'},{x:-.75,y:-1.05,c:'#fed78c'},{x:.95,y:.8,c:'#ada8fb'},{x:1.65,y:-.47,c:'#87beee'}];
  const ids=['qx','qy','sigma','metric'];
  const sliders=Object.fromEntries(ids.map(id=>[id,document.getElementById(id)]));
  const canvas=document.getElementById('geometry');
  const ctx=canvas.getContext('2d');
  const scale=124, cx=360, cy=245;
  const sx=x=>cx+x*scale, sy=y=>cy-y*scale;
  const weights=document.getElementById('weights');
  const bars=keys.map((key,i)=>{
    const row=document.createElement('div');
    row.className='weight';
    row.innerHTML='<span>Key '+(i+1)+'</span><div class="track"><div class="fill"></div></div><span class="number"></span>';
    row.querySelector('.fill').style.background=key.c;
    weights.append(row);
    return row;
  });
  function render(){
    const [x,y,sigma,metric]=ids.map(id=>Number(sliders[id].value));
    for(const id of ids) document.getElementById(id+'-value').textContent=Number(sliders[id].value).toFixed(2);
    const scores=keys.map(k=>-(metric*(x-k.x)**2+(y-k.y)**2)/(2*sigma**2));
    const max=Math.max(...scores), shifted=scores.map(s=>Math.exp(s-max));
    const p=shifted.map(a=>a/shifted.reduce((sum,b)=>sum+b,0));
    ctx.fillStyle='#0e192c';ctx.fillRect(0,0,720,490);
    ctx.lineWidth=1;ctx.strokeStyle='#26364e';ctx.beginPath();
    for(let i=-3;i<=3;i+=.5){ctx.moveTo(sx(i),0);ctx.lineTo(sx(i),490);}
    for(let i=-2;i<=2;i+=.5){ctx.moveTo(0,sy(i));ctx.lineTo(720,sy(i));}
    ctx.stroke();
    for(const t of [2,1.5,1,.5]){
      ctx.beginPath();ctx.ellipse(sx(x),sy(y),t*sigma*scale/Math.sqrt(metric),t*sigma*scale,0,0,Math.PI*2);
      ctx.fillStyle='rgba(83,224,187,.045)';ctx.fill();
      ctx.strokeStyle='rgba(117,239,208,.47)';ctx.lineWidth=1.5;ctx.stroke();
    }
    keys.forEach((k,i)=>{
      ctx.beginPath();ctx.moveTo(sx(x),sy(y));ctx.lineTo(sx(k.x),sy(k.y));
      ctx.globalAlpha=.14+.81*p[i];ctx.strokeStyle=k.c;ctx.lineWidth=1+6*p[i];ctx.stroke();ctx.globalAlpha=1;
      ctx.beginPath();ctx.arc(sx(k.x),sy(k.y),7+7*p[i],0,2*Math.PI);ctx.fillStyle=k.c;ctx.fill();
      ctx.font='700 19px system-ui';ctx.fillText('K'+(i+1),sx(k.x)+15,sy(k.y)-9);
      bars[i].querySelector('.fill').style.width=(100*p[i])+'%';
      bars[i].querySelector('.number').textContent=(100*p[i]).toFixed(1)+'%';
    });
    ctx.beginPath();ctx.arc(sx(x),sy(y),10,0,2*Math.PI);ctx.fillStyle='#75efd0';ctx.fill();
    ctx.strokeStyle='#0c1425';ctx.lineWidth=3;ctx.stroke();
    ctx.fillStyle='#75efd0';ctx.font='700 20px system-ui';ctx.fillText('q',sx(x)+15,sy(y)-9);
  }
  function move(event){
    const b=canvas.getBoundingClientRect();
    sliders.qx.value=(((event.clientX-b.left)/b.width*720-cx)/scale).toFixed(2);
    sliders.qy.value=((cy-(event.clientY-b.top)/b.height*490)/scale).toFixed(2);
    render();
  }
  canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);move(e);});
  canvas.addEventListener('pointermove',e=>{if(canvas.hasPointerCapture(e.pointerId)) move(e);});
  Object.values(sliders).forEach(s=>s.addEventListener('input',render));
  document.getElementById('reset').addEventListener('click',()=>{ids.forEach(id=>{sliders[id].value=sliders[id].defaultValue;});render();});

  render();
}

function initRevision() {
  const releases=[[5,102.4],[12,100.9],[23,101.6],[30,101.2]];
  const cutoff=document.getElementById('cutoff');
  function asOf(){
    const day=Number(cutoff.value);
    document.getElementById('day-line').style.left = `${100 * day / Number(cutoff.max)}%`;
    const available=releases.filter(r=>r[0]<=day);
    const current=available.at(-1);
    for (const mark of document.querySelectorAll('.release-mark')) {
      mark.classList.toggle('future', Number(mark.dataset.day) > day);
      mark.classList.toggle('winner', Number(mark.dataset.day) === current?.[0]);
    }
    document.getElementById('cutoff-value').textContent=day;
    document.getElementById('choice').textContent=current?'Selected value '+current[1]:'No record available yet';
    const body=document.getElementById('revisions');
    body.replaceChildren(...releases.map((r,i)=>{
      const tr=document.createElement('tr');
      if(r===current) tr.className='winner';
      [i+1,r[0],r[1],r===current?'Selected':r[0]>day?'Future':'Superseded'].forEach(v=>{
        const td=document.createElement('td');td.textContent=v;tr.append(td);
      });
      return tr;
    }));
  }
  cutoff.addEventListener('input',asOf);
  asOf();
}

function initLocalAnchors(lab) {
  const query = lab.querySelector('#query-frame-angle');
  const key = lab.querySelector('#key-frame-angle');
  const ctx = lab.querySelector('#anchor-frames').getContext('2d');
  const rotate = ([x, y], degrees) => {
    const angle = degrees * Math.PI / 180;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [c * x - s * y, s * x + c * y];
  };
  const dot = ([x, y], [a, b]) => x * a + y * b;
  const choice = score => Math.abs(score) < 1e-10 ? 'a tie' : score > 0 ? 'the first candidate' : 'the second candidate';
  const format = score => {
    if (Math.abs(score) < .005) return '0.00';
    return (score < 0 ? '−' : '+') + Math.abs(score).toFixed(2);
  };

  function drawFrame(origin, title, data, anchor, dataLabel) {
    const baseline = 140;
    const scale = 43;
    ctx.strokeStyle = '#32445f';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(origin - 124, baseline);
    ctx.lineTo(origin + 124, baseline);
    ctx.moveTo(origin, 49);
    ctx.lineTo(origin, 234);
    ctx.stroke();
    ctx.fillStyle = '#e5eefb';
    ctx.font = '600 17px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText(title, origin, 26);
    ctx.textAlign = 'left';
    for (const [vector, label, color] of [[anchor, 'Anchor', '#87beee'], [data, dataLabel, '#75efd0']]) {
      const x = origin + vector[0] * scale;
      const y = baseline - vector[1] * scale;
      const angle = Math.atan2(y - baseline, x - origin);
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(origin, baseline);
      ctx.lineTo(x, y);
      ctx.lineTo(x - 10 * Math.cos(angle - .42), y - 10 * Math.sin(angle - .42));
      ctx.moveTo(x, y);
      ctx.lineTo(x - 10 * Math.cos(angle + .42), y - 10 * Math.sin(angle + .42));
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = '600 13px system-ui';
      const alignLeft = x + 8 + ctx.measureText(label).width <= origin + 147;
      ctx.textAlign = alignLeft ? 'left' : 'right';
      ctx.fillText(label, x + (alignLeft ? 8 : -8), Math.max(43, y - 8));
    }
  }

  function render() {
    const queryAngle = Number(query.value);
    const keyAngle = Number(key.value);
    const q = rotate([1, .5], queryAngle);
    const qa = rotate([1, 0], queryAngle);
    const d = rotate([2, -1], keyAngle);
    const ka = rotate([1, 0], keyAngle);
    const queryDot = dot(q, qa);
    const keyDot = dot(d, ka);
    const direct = dot(q, d);
    const local = queryDot * keyDot;
    lab.querySelector('#query-frame-degrees').value = queryAngle + '°';
    lab.querySelector('#key-frame-degrees').value = keyAngle + '°';
    lab.querySelector('#query-anchor-dot').textContent = format(queryDot);
    lab.querySelector('#key-anchor-dot').textContent = format(keyDot);
    lab.querySelector('#direct-anchor-dot').textContent = format(direct);
    lab.querySelector('#local-anchor-product').textContent = format(local);
    lab.querySelector('#local-anchor-reading').textContent =
      'The direct dot gives ' + choice(direct) + '. The local product gives ' + choice(local) + '.';
    if (ctx) {
      ctx.fillStyle = '#0e192c';
      ctx.fillRect(0, 0, 720, 270);
      drawFrame(178, 'Query frame', q, qa, 'Query');
      drawFrame(541, 'Key frame', d, ka, 'Key difference');
    }
  }

  query.addEventListener('input', render);
  key.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initArrivalLab(lab) {
  const publication = document.getElementById('publication-cutoff');
  const arrival = document.getElementById('arrival-cutoff');
  const publicationValue = document.getElementById('publication-value');
  const arrivalValue = document.getElementById('arrival-value');
  const choice = document.getElementById('arrival-choice');
  const rows = Array.from(lab.querySelectorAll('tbody tr'));

  function render() {
    const p = Number(publication.value);
    const k = Number(arrival.value);
    const winner = rows.filter(row => Number(row.dataset.published) <= p && Number(row.dataset.arrived) <= k).at(-1);
    publicationValue.value = p;
    arrivalValue.value = k;
    choice.textContent = winner
      ? `Publication day ${winner.dataset.published} · selected value ${winner.cells[2].textContent}`
      : 'No record available by both cutoffs';
    for (const row of rows) {
      row.classList.toggle('winner', row === winner);
      if (row === winner) {
        row.cells[3].textContent = 'Selected';
      } else if (Number(row.dataset.published) > p) {
        row.cells[3].textContent = 'Publication after cutoff';
      } else if (Number(row.dataset.arrived) > k) {
        row.cells[3].textContent = 'Arrival after cutoff';
      } else {
        row.cells[3].textContent = 'Superseded';
      }
    }
  }

  publication.addEventListener('input', render);
  arrival.addEventListener('input', render);
  render();
}

const theme = document.getElementById('theme');
const menu = document.getElementById('course-menu');
menu.hidden = false;
menu.addEventListener('click', () => {
  menu.setAttribute('aria-expanded', menu.getAttribute('aria-expanded') === 'false');
});
function applyTheme(value) {
  if (value === 'light' || value === 'dark') {
    document.documentElement.dataset.theme = value;
  } else {
    delete document.documentElement.dataset.theme;
  }
}
try {
  const savedTheme = localStorage.getItem('kam-course-theme');
  if (savedTheme === 'light' || savedTheme === 'dark') theme.value = savedTheme;
} catch {
  // The course still follows the system when browser storage is unavailable.
}
applyTheme(theme.value);
theme.addEventListener('change', () => {
  applyTheme(theme.value);
  try {
    localStorage.setItem('kam-course-theme', theme.value);
  } catch {
    // Keep the current selection for this page even without storage.
  }
});

const percent = fraction => (fraction * 100).toFixed(1) + '%';

function initBlend(gap) {
  function render() {
    const delta = Number(gap.value);
    const first = 1 / (1 + Math.exp(-delta));
    const read = 10 * first + 20 * (1 - first);
    document.getElementById('score-gap-value').textContent = delta.toFixed(2);
    document.getElementById('weight-first').style.width = percent(first);
    document.getElementById('blend-marker').style.left = percent((read - 10) / 10);
    document.getElementById('blend-result').textContent =
      `Weights ${percent(first)} and ${percent(1 - first)}. Read ${read.toFixed(2)}°.`;
  }
  gap.addEventListener('input', render);
  render();
}

function initKeyValueInteraction(lab) {
  const slot = lab.querySelector('#kv-edited-slot');
  const originalRead = lab.querySelector('#kv-original-weights-read');
  const editedRead = lab.querySelector('#kv-edited-weights-read');
  const originalEffect = lab.querySelector('#kv-original-weights-effect');
  const editedEffect = lab.querySelector('#kv-edited-weights-effect');
  const result = lab.querySelector('#kv-interaction-result');
  const signed = number => number < 0 ? `−${Math.abs(number)}` : `+${number}`;

  function render() {
    const first = [1, 2][Number(slot.value)];
    const second = [2, 1][Number(slot.value)];
    originalRead.textContent = first;
    editedRead.textContent = second;
    originalEffect.textContent = signed(first);
    editedEffect.textContent = signed(second);
    result.textContent = `Interaction = ${second} − ${first} = ${signed(second - first)}.`;
  }

  slot.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initDownstreamInteraction(lab) {
  const curvature = lab.querySelector('#downstream-curvature');
  const transport = lab.querySelector('#downstream-transport');
  const rectangle = lab.querySelector('#downstream-rectangle');
  const total = lab.querySelector('#downstream-total');
  const status = lab.querySelector('#downstream-result');

  function render() {
    const [moved, created, combined] = [
      ['+1', '0', '+1'],
      ['+2/7', '−2/7', '0'],
      ['+1/6', '−1/3', '−1/6'],
    ][Number(curvature.value)];
    transport.textContent = moved;
    rectangle.textContent = created;
    total.textContent = combined;
    status.textContent = `Local interaction +1. Output interaction ${combined}.`;
  }

  curvature.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initObservationLinks(lab) {
  const topology = lab.querySelector('#observation-topology');
  const flipped = lab.querySelector('#observation-world');
  const bridgeCell = lab.querySelector('#observation-bridge');
  const result = lab.querySelector('#observation-result');

  function render() {
    const bridge = flipped.checked ? '−1' : '+1';
    const held = flipped.checked ? '+1' : '−1';
    if (topology.checked) {
      bridgeCell.textContent = bridge;
      result.textContent = `The path product (+1) × (−1) × (${bridge}) forces the held label ${held}.`;
    } else {
      bridgeCell.textContent = 'Unobserved';
      result.textContent = `The held label is ${held}. The training comparisons allow both signs.`;
    }
  }

  topology.addEventListener('change', render);
  flipped.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initWriteInterval(lab) {
  const offset = lab.querySelector('#write-interval-offset');
  const multiplier = lab.querySelector('#write-interval-multiplier');
  const mass = lab.querySelector('#write-interval-mass');
  const result = lab.querySelector('#write-interval-result');

  function render() {
    const oddsMultiplier = 2 ** Number(offset.value);
    const heldOdds = 4 * oddsMultiplier;
    const weight = heldOdds / (1 + heldOdds);
    multiplier.textContent = oddsMultiplier.toFixed(2);
    offset.setAttribute('aria-valuetext', multiplier.textContent);
    mass.value = weight;
    result.textContent = 'X wins in the held row. The training signs stay fixed. The head writes ' +
      weight.toFixed(3) + '.';
  }

  for (const button of lab.querySelectorAll('[data-write-interval-offset]')) {
    button.addEventListener('click', () => {
      offset.value = button.dataset.writeIntervalOffset;
      render();
    });
  }
  offset.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initLexicalRoster(lab) {
  const concentrate = lab.querySelector('#lexical-outside-concentrate');
  const first = lab.querySelector('#lexical-outside-first');
  const other = lab.querySelector('#lexical-outside-other');
  const result = lab.querySelector('#lexical-roster-result');

  function render() {
    first.textContent = concentrate.checked ? '9/20' : '7/40';
    other.textContent = concentrate.checked ? '1/12' : '7/40';
    result.textContent = concentrate.checked
      ? 'A still wins among the codes. Outside token 1 wins the full vocabulary. A’s loss is ln 5.'
      : 'A wins both the code comparison and the full vocabulary. Its loss is ln 5.';
  }

  concentrate.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initCausalPaths(lab) {
  const direct = lab.querySelector('#causal-cut-direct');
  const relay = lab.querySelector('#causal-cut-relay');
  const result = lab.querySelector('#causal-paths-result');

  function render() {
    if (direct.checked && relay.checked) {
      result.textContent = 'Both routes are hidden. The final row is 0.';
    } else if (direct.checked) {
      result.textContent = 'The relay through row 1 still carries the source value. The final row is 1.';
    } else if (relay.checked) {
      result.textContent = 'The direct read from row 0 still carries the source value. The final row is 1.';
    } else {
      result.textContent = 'Two reads carry the source value. The final row is 1.';
    }
  }

  direct.addEventListener('change', render);
  relay.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initRelayIdentifiability(lab) {
  const slider = lab.querySelector('#relay-theta');
  const value = lab.querySelector('#relay-theta-value');
  const result = lab.querySelector('#relay-content-effect');

  function render() {
    const theta = Number(slider.value);
    const reduction = 0.6 * (1 - theta);
    value.value = theta.toString();
    slider.setAttribute('aria-valuetext', value.value);
    if (reduction === 0) {
      result.textContent = 'Keeping the original mask and zeroing the relay leaves the score unchanged.';
      return;
    }
    const verb = reduction > 0 ? 'lowers' : 'raises';
    result.textContent = `Keeping the original mask and zeroing the relay ${verb} the score by ${Math.abs(reduction).toFixed(2)}.`;
  }

  slider.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initSupports(context) {
  function render() {
    const delta = Number(context.value);
    const query = 1 + delta;
    const firstScore = -(query ** 2) / 2;
    const secondScore = -((query - 4) ** 2) / 2;
    const first = 1 / (1 + Math.exp(secondScore - firstScore));
    const output = query - first + (1 - first);
    document.getElementById('context-value').textContent = delta.toFixed(2);
    document.getElementById('support-marker').style.left = percent(query / 4);
    document.getElementById('support-first').style.width = percent(first);
    document.getElementById('support-result').textContent =
      `Query ${query.toFixed(2)}. Weights ${percent(first)} and ${percent(1 - first)}. Output ${output.toFixed(3)}.`;
  }
  context.addEventListener('input', render);
  render();
}

function initCohorts(select) {
  const models = ['Context-aware pair scorer', 'Learned sequential', 'Learned single-shot top two'];
  // SUPPORT_LINKS.md, evidence recovery counts for the three displayed heads.
  const cohorts = {
    all: { n: 768, hits: [346, 136, 117], note: '468 of 768 pools contain both supports, giving a 60.9% coverage ceiling.' },
    linked: { n: 368, hits: [323, 108, 94], note: 'Both supports are available and one article mentions the other’s title.' },
    unlinked: { n: 100, hits: [23, 28, 23], note: 'Sequential retrieval has the largest count in this smaller cohort.' },
    missing: { n: 300, hits: [0, 0, 0], note: 'Each selector must choose from its pool. A missing support makes success impossible.' },
  };
  const bars = document.getElementById('cohort-bars');
  const rows = models.map(() => {
    const row = document.createElement('div');
    row.className = 'cohort-row';
    row.innerHTML = '<p></p><div class="track" aria-hidden="true"><div class="fill"></div></div>';
    return row;
  });
  bars.replaceChildren(...rows);
  function render() {
    const { n, hits, note } = cohorts[select.value];
    rows.forEach((row, i) => {
      const rate = percent(hits[i] / n);
      row.querySelector('p').textContent = `${models[i]}: ${hits[i]} / ${n} (${rate})`;
      row.querySelector('.fill').style.width = rate;
    });
    document.getElementById('cohort-note').textContent = note;
  }
  select.addEventListener('change', render);
  render();
}

function initMathGrader(select) {
  // GSM8K_FORMAT_EFFECTS.md, Llama hash prompt. Each denominator is 512 items × 3 seeds.
  const counts = { shared: { kam: 1342, dot: 1300 }, marked: { kam: 1324, dot: 1293 }, strict: { kam: 821, dot: 905 } };
  const n = 1536;
  function render() {
    const scores = counts[select.value];
    for (const arm of ['kam', 'dot']) {
      const label = arm === 'kam' ? 'KAM' : 'Dot';
      const score = (100 * scores[arm] / n).toFixed(2);
      document.getElementById(`math-${arm}-score`).textContent = `${label} ${score}%`;
      document.getElementById(`math-${arm}-bar`).style.width = `${score}%`;
    }
    const delta = (scores.kam - scores.dot) * 100 / n;
    const leader = delta > 0 ? 'KAM' : 'Dot';
    document.getElementById('math-grader-gap').textContent =
      `${leader} leads by ${Math.abs(delta).toFixed(2)} percentage points.`;
  }
  select.addEventListener('change', render);
  render();
  document.getElementById('math-grader-lab').hidden = false;
  document.getElementById('math-grader-fallback').hidden = true;
}

function initRetainedMass(lab) {
  const inputs = Array.from(lab.querySelectorAll('input[type="checkbox"]'));
  const marker = document.getElementById('mass-marker');
  const reading = document.getElementById('mass-reading');

  function render() {
    const kept = inputs.filter(input => input.checked);
    const mass = kept.reduce((sum, input) => sum + Number(input.dataset.mass), 0);
    const weightedThirds = kept.reduce((sum, input) =>
      sum + Number(input.dataset.mass) * Number(input.dataset.valueThirds), 0);
    const output = weightedThirds / (3 * mass);
    for (const input of inputs) input.disabled = input.checked && kept.length === 1;
    marker.style.left = percent((output + 1) / 2);
    reading.textContent = `Retained mass ${mass}%. Shortlist output ${output.toFixed(2)}. Absolute error ${Math.abs(output).toFixed(2)}.`;
  }

  for (const input of inputs) input.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initBinding(lab) {
  const controls = Array.from(lab.querySelectorAll('input[type="range"]'));
  const rows = Array.from(lab.querySelectorAll('tbody tr'));
  const reading = document.getElementById('binding-reading');
  const presets = {affine: [-1, 1, 1, 0], interaction: [0, 0, 0, 1]};
  const format = value => value.toFixed(2).replace('-', '−');

  function render() {
    const [offset, request, assignment, interaction] = controls.map(input => {
      const value = Number(input.value);
      lab.querySelector(`output[for="${input.id}"]`).value = format(value);
      return value;
    });
    let correct = 0;
    for (const row of rows) {
      const x = Number(row.dataset.x), y = Number(row.dataset.y);
      const score = offset + request * x + assignment * y + interaction * x * y;
      const hit = score * x * y > 0;
      row.classList.toggle('winner', hit);
      row.cells[3].textContent = format(score);
      row.cells[4].textContent = score === 0 ? 'Tie' : score > 0 ? 'Ada' : 'Ben';
      correct += Number(hit);
    }
    const ada = format(2 * (offset + interaction));
    const ben = format(2 * (offset - interaction));
    reading.textContent = `${correct} of 4 correct. Ada-target sum ${ada}. Ben-target sum ${ben}.`;
  }

  for (const input of controls) input.addEventListener('input', render);
  for (const button of lab.querySelectorAll('[data-binding-preset]')) {
    button.addEventListener('click', () => {
      controls.forEach((input, index) => { input.value = presets[button.dataset.bindingPreset][index]; });
      render();
    });
  }
  render();
  lab.hidden = false;
}

function initRouteCertificate(lab) {
  const sliders = Array.from(lab.querySelectorAll('input[type="range"]'));
  const range = document.getElementById('route-span');
  const probability = document.getElementById('route-probability');
  const result = document.getElementById('route-reading');
  const percent = value => `${Number((value / 100).toFixed(2))}%`;

  function render() {
    const [weight, first, other] = sliders.map(input => {
      const value = Number(input.value);
      lab.querySelector(`output[for="${input.id}"]`).value = `${value}%`;
      return value;
    });
    // Products of integer percentages have denominator 10,000.
    const low = weight * first;
    const high = low + (100 - weight) * 100;
    const chosen = low + (100 - weight) * other;
    range.style.left = percent(low);
    range.style.width = percent(high - low);
    probability.style.left = percent(chosen);
    const conclusion = low > 5000 ? 'Endpoint B is already determined.'
      : high < 5000 ? 'Endpoint A is already determined.' : 'Read the other path to settle the choice.';
    result.textContent = `Possible B score ${percent(low)}–${percent(high)}. ${conclusion} Revealed B score ${percent(chosen)}.`;
  }

  for (const input of sliders) input.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initTemperature(lab) {
  const beta = document.getElementById('temperature-beta');
  const gap = document.getElementById('temperature-gap');
  const bar = document.getElementById('temperature-mass');
  const reading = document.getElementById('temperature-reading');
  const offsets = [0, .25, .5, .75];

  function render() {
    const inverse = Number(beta.value), boundary = Number(gap.value);
    for (const control of [beta, gap]) {
      lab.querySelector(`output[for="${control.id}"]`).value = Number(control.value).toFixed(2);
    }
    function odds(scale) {
      const kept = offsets.reduce((sum, x) => sum + Math.exp(scale * (boundary + x)), 0);
      const dropped = offsets.reduce((sum, x) => sum + Math.exp(-scale * x), 0);
      return dropped / kept;
    }
    const current = odds(inverse);
    const bound = odds(1) * Math.exp(-(inverse - 1) * boundary);
    const share = percent(1 / (1 + current));
    bar.style.width = share;
    reading.textContent = `Retained mass ${share}. Discarded-to-retained odds ${current.toPrecision(3)}. Upper bound ${bound.toPrecision(3)}.`;
  }

  for (const control of [beta, gap]) control.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initCalibration(lab) {
  const scale = lab.querySelector('#calibration-scale');
  const display = lab.querySelector('output[for="calibration-scale"]');
  const firstLoss = lab.querySelector('#calibration-first');
  const secondLoss = lab.querySelector('#calibration-second');
  const reading = lab.querySelector('#calibration-reading');
  const firstMargins = [Math.log(2), -Math.log(7)];
  const secondMargins = [-Math.log(2), -Math.log(2)];

  function render() {
    const value = Number(scale.value);
    function meanLoss(margins) {
      return margins.reduce((sum, margin) => sum + Math.log1p(Math.exp(-value * margin)), 0)
        / margins.length;
    }
    const first = meanLoss(firstMargins).toFixed(4);
    const second = meanLoss(secondMargins).toFixed(4);
    display.value = value.toFixed(2);
    firstLoss.textContent = first;
    secondLoss.textContent = second;
    reading.textContent = 'Reader one still gets 1 of 2 right at ' + first + ' nats. '
      + 'Reader two gets 0 of 2 right at ' + second + ' nats.';
  }

  scale.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initMirroredViews(lab) {
  const control = lab.querySelector('#mirrored-view-interaction');
  const value = lab.querySelector('output');
  const scores = [...lab.querySelectorAll('[data-mirror-row]')];
  const same = lab.querySelector('#mirrored-view-same');
  const opposite = lab.querySelector('#mirrored-view-opposite');
  const reading = lab.querySelector('#mirrored-view-reading');

  function format(margin) {
    const sign = margin > 0 ? '+' : margin < 0 ? '−' : '';
    return sign + Math.abs(margin).toFixed(2);
  }

  function update() {
    // Work in hundredths so the exact tie in the illustration stays a tie.
    const interaction = Math.round(Number(control.value) * 100);
    value.textContent = format(interaction / 100);
    for (const cell of scores) {
      const role = Number(cell.dataset.mirrorRow);
      const layout = Number(cell.dataset.mirrorLayout);
      const aligned = 100 + 125 * role + 75 * layout + role * layout * interaction;
      cell.textContent = format(aligned / 100);
    }
    same.textContent = format((100 + interaction) / 100);
    opposite.textContent = format((100 - interaction) / 100);
    const magnitude = Math.abs(interaction);
    reading.textContent = magnitude < 100
      ? 'Both diagonals agree with the positive full mean.'
      : magnitude === 100
        ? 'One diagonal ties. The full mean is still positive.'
        : 'One diagonal reverses. The full mean is still positive.';
  }

  control.addEventListener('input', update);
  update();
  lab.hidden = false;
}

function initSourceClock(lab) {
  const cutoff = document.getElementById('source-clock-cutoff');
  const reading = document.getElementById('source-clock-reading');
  const options = Array.from(lab.querySelectorAll('input[name="source-clock"]'));
  const editions = [
    {name:'v4.33.0', commit:'2026-08-10T09:12:31Z', published:'2026-08-10T10:28:19Z'},
    {name:'v4.34.0', commit:'2026-09-15T00:29:41Z', published:'2026-09-15T09:06:46Z'},
  ];

  function render() {
    const choice = options.find(option => option.checked).value;
    const eligible = editions.filter(row => row[choice] <= cutoff.value);
    const last = eligible.at(-1);
    const clock = choice === 'commit' ? 'source commit' : 'public release';
    reading.textContent = `Selected edition ${last.name}. Its ${clock} time is ${last[choice].slice(11,19)} UTC on ${last[choice].slice(0,10)}.`;
  }

  cutoff.addEventListener('change', render);
  for (const input of options) input.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initIssueSupport(lab) {
  const cutoff = lab.querySelector('#issue-support-cutoff');
  const reading = lab.querySelector('#issue-support-reading');
  const forecasts = [...lab.querySelectorAll('input[name="updated-wind"]')];
  const revisedIssueMinute = 12 * 60;
  const originalWind = 35;

  function render() {
    const revised = Number(cutoff.value) >= revisedIssueMinute;
    const advisory = revised ? 2 : 1;
    const wind = revised ? Number(forecasts.find(option => option.checked).value) : originalWind;
    const baseline = !revised ? 'gets both right' : wind === originalWind ? 'gets only the wind right' : 'gets both wrong';
    reading.textContent = `Correct result: Advisory ${advisory}, ${wind} knots. Citing Advisory 1 and answering ${originalWind} knots ${baseline}.`;
  }

  cutoff.addEventListener('change', render);
  for (const input of forecasts) input.addEventListener('change', render);
  render();
  lab.hidden = false;
}

function initCacheShift(lab) {
  const slider = document.getElementById('cache-shift');
  const amount = lab.querySelector('output[for="cache-shift"]');
  const reading = document.getElementById('cache-shift-reading');
  const rows = Array.from(lab.querySelectorAll('tr[data-margin]'));
  const choice = value => value > 0 ? 'A' : value < 0 ? 'D' : 'Tie';

  function render() {
    const shift = Number(slider.value);
    amount.value = shift.toFixed(6);
    const choices = rows.map(row => {
      const margin = Number(row.dataset.margin) + shift;
      const winner = choice(margin);
      row.cells[1].textContent = margin.toFixed(6).replace('-', '−');
      row.cells[2].textContent = winner;
      return winner;
    });
    const [reference, shared, copied] = choices;
    const name = value => value === 'Tie' ? 'a tie' : value;
    reading.textContent = shared === copied
      ? `The two cache readers report ${name(shared)}. Full Flash reports ${name(reference)}.`
      : `The cache readers disagree. The guard uses the full Flash result, ${name(reference)}.`;
  }

  slider.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initPerplexityMixture(lab) {
  const slider = document.getElementById('govreport-share');
  const value = lab.querySelector('output');
  const fill = document.getElementById('govreport-mixture-fill');
  const reading = document.getElementById('perplexity-mixture-reading');
  const gov = Math.log1p(Number(lab.dataset.govChange));
  const wiki = Math.log1p(Number(lab.dataset.wikiChange));
  const equal = (100 * wiki / (wiki - gov)).toFixed(1);

  function render() {
    const percent = Number(slider.value);
    const p = percent / 100;
    const difference = 100 * Math.expm1(p * gov + (1 - p) * wiki);
    const direction = difference > 0 ? 'higher' : 'lower';
    value.value = `${percent}%`;
    fill.style.width = value.value;
    reading.textContent = `KAM perplexity is ${Math.abs(difference).toFixed(3)}% ${direction}. The estimates tie near a ${equal}% GovReport share.`;
  }

  slider.addEventListener('input', render);
  render();
  lab.hidden = false;
}

function initMarkovHistory(lab) {
  const histories = {
    original: 'AABABBAABA',
    reordered: 'AAABABBABA',
    altered: 'ABAABABABA',
  };
  const select = lab.querySelector('#markov-history-choice');
  const path = lab.querySelector('#markov-history-path');
  const result = lab.querySelector('#markov-history-result');

  function render() {
    const symbols = [...histories[select.value]];
    let aa = 0;
    let ab = 0;
    for (let i = 0; i + 1 < symbols.length; i++) {
      if (symbols[i] !== 'A') continue;
      if (symbols[i + 1] === 'A') aa++;
      else ab++;
    }
    const probability = (100 * (ab + 1) / (aa + ab + 2)).toFixed(1);
    path.textContent = symbols.join(' → ');
    result.textContent = `A → A occurred ${aa} times and A → B occurred ${ab} times. The probability of B is (${ab} + 1) / (${aa} + ${ab} + 2) = ${probability}%.`;
  }

  select.addEventListener('change', render);
  render();
}

function initSupportRank(lab) {
  const keys = [[1, 0], [-.5, Math.sqrt(3) / 2], [-.5, -Math.sqrt(3) / 2]];
  const names = ['A', 'B', 'C'];
  const sliders = ['x', 'y'].map(axis => lab.querySelector('#rank-query-' + axis));
  const labels = ['x', 'y'].map(axis => lab.querySelector('#rank-' + axis + '-value'));
  const edge = lab.querySelector('#rank-edge');
  const point = lab.querySelector('#rank-read');
  const label = lab.querySelector('#rank-result');
  const screen = ([x, y]) => [180 + 60 * x, 125 - 60 * y];

  function render() {
    const [x, y] = sliders.map((control, axis) => {
      const value = Number(control.value);
      labels[axis].value = value.toFixed(2);
      return value;
    });
    const ranked = keys.map(([kx, ky], index) => ({index, score: kx * x + ky * y}));
    ranked.sort((a, b) => b.score - a.score || a.index - b.index);
    const [a, b] = ranked;
    const weight = 1 / (1 + Math.exp(b.score - a.score));
    const first = keys[a.index].map(v => 2 * v);
    const second = keys[b.index].map(v => 2 * v);
    const output = first.map((v, axis) => weight * v + (1 - weight) * second[axis]);
    const [px, py] = screen(output);
    edge.setAttribute('d', `M${screen(first).join(' ')} L${screen(second).join(' ')}`);
    point.setAttribute('cx', px);
    point.setAttribute('cy', py);
    label.textContent = `Supports ${names[a.index]} and ${names[b.index]}. Weights ${(100 * weight).toFixed(1)}% and ${(100 * (1 - weight)).toFixed(1)}%. Read (${output.map(v => v.toFixed(2)).join(', ')}).`;
  }

  sliders.forEach(control => control.addEventListener('input', render));
  render();
}

const supportRankLab = document.getElementById('support-rank-lab');
if (supportRankLab) initSupportRank(supportRankLab);

const markovHistoryLab = document.getElementById('markov-history-lab');
if (markovHistoryLab) initMarkovHistory(markovHistoryLab);

if (document.getElementById('geometry')) initGeometry();
if (document.getElementById('cutoff')) initRevision();
const arrivalLab = document.getElementById('arrival-lab');
if (arrivalLab) initArrivalLab(arrivalLab);
const gap = document.getElementById('score-gap');
if (gap) initBlend(gap);
const keyValueLab = document.getElementById('key-value-interaction-lab');
if (keyValueLab) initKeyValueInteraction(keyValueLab);
const downstreamLab = document.getElementById('downstream-interaction-lab');
if (downstreamLab) initDownstreamInteraction(downstreamLab);
const observationLinks = document.getElementById('observation-links-lab');
if (observationLinks) initObservationLinks(observationLinks);
const writeInterval = document.querySelector('#write-interval-lab');
if (writeInterval) initWriteInterval(writeInterval);
const lexicalRoster = document.getElementById('lexical-roster-lab');
if (lexicalRoster) initLexicalRoster(lexicalRoster);
const causalPaths = document.getElementById('causal-paths-lab');
if (causalPaths) initCausalPaths(causalPaths);
const relayIdentifiability = document.getElementById('relay-identifiability-lab');
if (relayIdentifiability) initRelayIdentifiability(relayIdentifiability);
const context = document.getElementById('context-delta');
if (context) initSupports(context);
const cohort = document.getElementById('cohort');
if (cohort) initCohorts(cohort);
const mathGrader = document.getElementById('math-grader');
if (mathGrader) initMathGrader(mathGrader);
const massLab = document.getElementById('mass-lab');
if (massLab) initRetainedMass(massLab);
const localAnchorLab = document.getElementById('local-anchor-lab');
if (localAnchorLab) initLocalAnchors(localAnchorLab);
const bindingLab = document.getElementById('binding-lab');
if (bindingLab) initBinding(bindingLab);
const routeLab = document.getElementById('route-lab');
if (routeLab) initRouteCertificate(routeLab);
const temperatureLab = document.getElementById('temperature-lab');
if (temperatureLab) initTemperature(temperatureLab);
const calibrationLab = document.getElementById('calibration-lab');
if (calibrationLab) initCalibration(calibrationLab);
function initPositionOrigin(lab) {
  const angle = lab.querySelector('#position-angle');
  const value = lab.querySelector('#position-angle-value');
  const score = lab.querySelector('#position-add-score');

  function render() {
    const degrees = Number(angle.value);
    value.textContent = `${degrees}°`;
    score.textContent = (2 + 2 * Math.cos(degrees * Math.PI / 180)).toFixed(2);
  }

  angle.addEventListener('input', render);
  render();
  lab.hidden = false;
}

const positionOriginLab = document.getElementById('position-origin-lab');
if (positionOriginLab) initPositionOrigin(positionOriginLab);
const mirroredViewLab = document.getElementById('mirrored-view-lab');
if (mirroredViewLab) initMirroredViews(mirroredViewLab);
const sourceClockLab = document.getElementById('source-clock-lab');
if (sourceClockLab) initSourceClock(sourceClockLab);
const issueSupportLab = document.getElementById('issue-support-lab');
if (issueSupportLab) initIssueSupport(issueSupportLab);
const cacheShiftLab = document.getElementById('cache-shift-lab');
if (cacheShiftLab) initCacheShift(cacheShiftLab);
const perplexityMixtureLab = document.getElementById('perplexity-mixture-lab');
if (perplexityMixtureLab) initPerplexityMixture(perplexityMixtureLab);

function initAdamwGauge(lab) {
  const scale = lab.querySelector('#adamw-scale');
  const displayed = lab.querySelector('#adamw-scale-value');
  const result = lab.querySelector('#adamw-gauge-result');
  const rate = 1 / 8;
  const canonical = (1 - rate) ** 2;
  function render() {
    const factor = Number(scale.value);
    const native = (factor - rate) * (1 / factor - rate);
    displayed.textContent = factor.toFixed(2);
    result.textContent = `Initial product 1.000000. Native update ${native.toFixed(6)}. Rescaled update ${canonical.toFixed(6)}.`;
  }
  scale.addEventListener('input', render);
  render();
  lab.hidden = false;
}

const adamwGaugeLab = document.getElementById('adamw-gauge-lab');
if (adamwGaugeLab) initAdamwGauge(adamwGaugeLab);

function initCausalCompaction(lab) {
  const layout = lab.querySelector('#compaction-layout');
  const slots = lab.querySelector('#compaction-slots');
  const bar = lab.querySelector('#compaction-first-weight');
  const result = lab.querySelector('#compaction-result');
  const positions = { masked: '0 · masked · 2', compacted: '0 · 2', renumbered: '0 · 1' };
  function render() {
    const gap = layout.value === 'renumbered' ? 1 : 2;
    const first = 1 / (1 + 2 ** gap);
    const second = 1 - first;
    slots.textContent = positions[layout.value];
    bar.style.width = `${100 * first}%`;
    result.textContent = `Position gap ${gap}. Weights ${(100 * first).toFixed(1)}% and ${(100 * second).toFixed(1)}%. Read ${(10 * first + 20 * second).toFixed(2)}.`;
  }
  layout.addEventListener('change', render);
  render();
  lab.hidden = false;
}

const causalCompactionLab = document.getElementById('causal-compaction-lab');
if (causalCompactionLab) initCausalCompaction(causalCompactionLab);

function initExpertSum(lab) {
  const order = lab.querySelector('#expert-sum-order');
  const rows = lab.querySelector('#expert-sum-steps').rows;
  const result = lab.querySelector('#expert-sum-result');
  const format = new Intl.NumberFormat('en-US');
  const original = [16777216, 1, -16777216];

  function render() {
    const values = order.value === 'cancel' ? [original[0], original[2], original[1]] : original;
    let total = 0;
    values.forEach((value, index) => {
      total = Math.fround(total + value);
      rows[index].cells[0].textContent = format.format(value);
      rows[index].cells[1].textContent = format.format(total);
    });
    result.textContent = `Final Float32 sum ${format.format(total)}. Exact real sum 1.`;
  }

  order.addEventListener('change', render);
  render();
  lab.hidden = false;
}

const expertSumLab = document.getElementById('expert-sum-lab');
if (expertSumLab) initExpertSum(expertSumLab);

function initAdditiveLogits(lab) {
  const slider = lab.querySelector('#logit-cue-divisor');
  const displayed = lab.querySelector('#logit-cue-divisor-value');
  const locationOptions = [...lab.querySelectorAll('input[name="logit-cue-b"]')];
  const rows = [...lab.querySelectorAll('tr[data-cue-a]')];
  const result = lab.querySelector('#additive-logit-result');
  const classNames = ['Correct', 'Distractor 1', 'Distractor 2'];
  function render() {
    const divisor = Number(slider.value);
    const shareDistractor = locationOptions.find(option => option.checked).value === 'same';
    displayed.textContent = divisor.toFixed(2);
    const cells = rows.map(row => {
      const a = Number(row.dataset.cueA);
      const b = Number(row.dataset.cueB);
      const weights = [2, 3 / divisor ** (a + (shareDistractor ? b : 0)), 3 / divisor ** (shareDistractor ? 0 : b)];
      const total = weights.reduce((sum, weight) => sum + weight, 0);
      const best = Math.max(...weights);
      const winners = weights.map((weight, index) => weight === best ? classNames[index] : '').filter(Boolean);
      row.cells[1].textContent = weights.map(weight => Number(weight.toFixed(2))).join(', ');
      row.cells[2].textContent = `${(200 / total).toFixed(1)}%`;
      row.cells[3].textContent = winners.length === 1 ? winners[0] : 'Tie';
      return { total, correct: Number(winners.length === 1 && winners[0] === classNames[0]) };
    });
    const [base, cueA, cueB, both] = cells;
    const lossInteraction = Math.log(cueA.total * cueB.total / (base.total * both.total));
    const accuracyInteraction = both.correct + base.correct - cueA.correct - cueB.correct;
    const signed = (value, digits) => value > 0 ? `+${value.toFixed(digits)}` : value.toFixed(digits);
    result.textContent = `Loss interaction ${signed(lossInteraction, 4)} nats. Hard-accuracy interaction ${signed(accuracyInteraction, 0)}.`;
  }
  slider.addEventListener('input', render);
  locationOptions.forEach(option => option.addEventListener('change', render));
  render();
  lab.hidden = false;
}

const additiveLogitLab = document.getElementById('additive-logit-lab');
if (additiveLogitLab) initAdditiveLogits(additiveLogitLab);

function initHiddenMass(lab) {
  const slider = lab.querySelector('#hidden-mass-dose');
  const dose = lab.querySelector('#hidden-mass-dose-value');
  const cells = lab.querySelectorAll('[data-hidden-mass-weight]');
  const status = lab.querySelector('#hidden-mass-summary');

  function render() {
    const numerator = Number(slider.value);
    const t = numerator / 60;
    const weights = [20 + numerator, 20 - 2 * numerator, 20 + numerator];
    dose.textContent = t.toFixed(3);
    slider.setAttribute('aria-valuetext', t.toFixed(3));
    cells.forEach((cell, index) => {
      cell.textContent = (weights[index] / 60).toFixed(3);
    });
    const winners = numerator < 0 ? 'The middle weight is largest.'
      : numerator > 0 ? 'The two outside weights tie for largest.' : 'The weights tie.';
    status.textContent = winners + ' The written value is ' + ((weights[1] + 2 * weights[2]) / 60).toFixed(2) + '.';
  }

  slider.addEventListener('input', render);
  render();
  lab.hidden = false;
}

const hiddenMassLab = document.getElementById('hidden-mass-lab');
if (hiddenMassLab) initHiddenMass(hiddenMassLab);

function initAntipodalWrite(lab) {
  const query = lab.querySelector('#antipodal-query');
  const axis = lab.querySelector('#antipodal-axis');
  const radialCells = lab.querySelectorAll('[data-radial]');
  const dotCells = lab.querySelectorAll('[data-dot]');
  const readout = lab.querySelector('#antipodal-read');
  const anchoredRows = [
    [0, -2, -1.5, -1.5],
    [0, 2, 0.5, 0.5],
    [0, 0, 1.5, -2.5],
  ];

  function render() {
    const weights = anchoredRows[Number(query.value)].map(Math.exp);
    const normalizer = weights.reduce((sum, weight) => sum + weight, 0);
    const radial = weights.map(weight => weight / normalizer);
    const x = radial[0] - radial[1];
    const y = radial[2] - radial[3];
    const radialXMass = radial[0] + radial[1];
    const dotXMass = (1 + x * x - y * y) / 2;
    const dotYMass = 1 - dotXMass;
    const dot = [(dotXMass + x) / 2, (dotXMass - x) / 2, (dotYMass + y) / 2, (dotYMass - y) / 2];
    const signedRead = [x, y].map(value => value.toFixed(3)).join(', ');
    radialCells.forEach((cell, index) => { cell.textContent = radial[index].toFixed(3); });
    dotCells.forEach((cell, index) => { cell.textContent = dot[index].toFixed(3); });
    if (axis.checked) {
      readout.textContent = `Radial writes (${signedRead}, ${radialXMass.toFixed(3)}). Dot writes (${signedRead}, ${dotXMass.toFixed(3)}).`;
    } else {
      readout.textContent = `Both heads write (${signedRead}).`;
    }
  }

  query.addEventListener('change', render);
  axis.addEventListener('change', render);
  render();
  lab.hidden = false;
}

const antipodalWriteLab = document.getElementById('antipodal-write-lab');
if (antipodalWriteLab) initAntipodalWrite(antipodalWriteLab);

function initKeyInterpolation(lab) {
  const slider = lab.querySelector('#key-interpolation-mix');
  const fraction = lab.querySelector('#key-interpolation-value');
  const aBar = lab.querySelector('#interpolation-score-a');
  const bBar = lab.querySelector('#interpolation-score-b');
  const aValue = lab.querySelector('#interpolation-value-a');
  const bValue = lab.querySelector('#interpolation-value-b');
  const result = lab.querySelector('#key-interpolation-result');
  const originalMargin = 0.4;
  const endpointDistances = Math.SQRT2 + Math.sqrt(0.8);

  function render() {
    const t = Number(slider.value);
    const originalPart = 1 - t;
    const a = originalPart / Math.hypot(originalPart, t);
    const bFirst = 0.6 * originalPart + t;
    const b = bFirst / Math.hypot(bFirst, 0.8 * originalPart);
    const margin = a - b;
    const drift = 2 * t * endpointDistances;
    const winner = Math.abs(margin) < 1e-10 ? 'The keys tie' : margin > 0 ? 'Key A wins' : 'Key B wins';
    const certificate = drift < originalMargin ? 'The bound certifies the original winner.' : 'The bound leaves the winner open.';
    fraction.textContent = t.toFixed(2);
    aBar.value = a;
    bBar.value = b;
    aValue.textContent = a.toFixed(3);
    bValue.textContent = b.toFixed(3);
    result.textContent = `${winner}. Margin ${margin.toFixed(3)}. Drift bound ${drift.toFixed(3)}. ${certificate}`;
  }

  slider.addEventListener('input', render);
  render();
  lab.hidden = false;
}

const keyInterpolationLab = document.getElementById('key-interpolation-lab');
if (keyInterpolationLab) initKeyInterpolation(keyInterpolationLab);

if (document.getElementById('outline')) {
  const oldLinks = {
    '#attention': 'attention.html',
    '#radial': 'radial.html',
    '#geometry-lab': 'radial.html#geometry-lab',
    '#explainer': 'radial.html#explainer',
    '#supports': 'supports.html',
    '#revision': 'revision.html',
    '#revision-lab': 'revision.html#revision-lab',
    '#evidence': 'evidence.html',
  };
  const chapter = oldLinks[location.hash];
  if (chapter) location.replace(chapter);
}

function initOddWalk(lab) {
  const slider = lab.querySelector('#odd-walk-shift');
  const output = lab.querySelector('#odd-walk-value');
  const options = [...lab.querySelectorAll('input[name="odd-walk-edges"]')];
  const values = ['a', 'b', 'c'].map(id => lab.querySelector(`#odd-walk-${id}`));
  const edge = lab.querySelector('#odd-walk-closure');
  const edgeValue = lab.querySelector('#odd-walk-ac');
  const status = lab.querySelector('#odd-walk-result');

  function render() {
    const shift = Number(slider.value);
    const [a, b, c] = [2 + shift, 5 - shift, 8 + shift];
    const closed = options.some(option => option.value === 'cycle' && option.checked);
    [a, b, c].forEach((value, index) => { values[index].textContent = value; });
    output.textContent = shift;
    edge.hidden = !closed;
    edgeValue.textContent = a + c;
    const observation = closed
      ? `A plus C is ${a + c}. ${shift === 0 ? 'All three sums agree.' : 'The observed sum is 10.'}`
      : 'A plus B is 7 and B plus C is 13. Both observed sums agree.';
    status.textContent = `Values A ${a}, B ${b}, C ${c}. ${observation}`;
  }

  slider.addEventListener('input', render);
  options.forEach(option => option.addEventListener('change', render));
  render();
  lab.hidden = false;
}

const oddWalkLab = document.getElementById('odd-walk-lab');
if (oddWalkLab) initOddWalk(oddWalkLab);

function initAliasRanking(lab) {
  const legend = lab.querySelector('#alias-legend');
  const otherMass = lab.querySelector('#alias-other-mass');
  const massLabel = lab.querySelector('#alias-mass-value');
  const unmixedFirst = lab.querySelector('#alias-unmixed-first');
  const unmixedSecond = lab.querySelector('#alias-unmixed-second');
  const resolvedFirst = lab.querySelector('#alias-resolved-first');
  const resolvedSecond = lab.querySelector('#alias-resolved-second');
  const odds = lab.querySelector('#alias-resolved-odds');
  const status = lab.querySelector('#alias-ranking-result');

  function render() {
    const mass = Number(otherMass.value);
    const percent = weight => `${(100 * weight / (4 + mass)).toFixed(1)}%`;
    const swapped = legend.value === 'swapped';
    massLabel.value = String(mass);
    unmixedFirst.textContent = percent(3);
    unmixedSecond.textContent = percent(1);
    resolvedFirst.textContent = swapped ? percent(1) : percent(3);
    resolvedSecond.textContent = swapped ? percent(3) : percent(1);
    odds.textContent = swapped ? '1 to 3' : '3 to 1';
    status.textContent = swapped
      ? 'Record 2 is correct. Unmixed keys choose record 1. Alias-resolved keys choose record 2.'
      : 'Record 1 is correct. Both score tables choose it.';
  }

  legend.addEventListener('change', render);
  otherMass.addEventListener('input', render);
  render();
  lab.hidden = false;
}

const aliasRankingLab = document.getElementById('alias-ranking-lab');
if (aliasRankingLab) initAliasRanking(aliasRankingLab);

const adaptiveRiskLab = document.getElementById('adaptive-risk-lab');
if (adaptiveRiskLab) {
  const mixture = adaptiveRiskLab.querySelector('#adaptive-risk-mixture');
  const mixtureLabel = adaptiveRiskLab.querySelector('#adaptive-risk-q');
  const trainedLabel = adaptiveRiskLab.querySelector('#adaptive-risk-trained-value');
  const currentLabel = adaptiveRiskLab.querySelector('#adaptive-risk-current-value');
  const trainedBar = adaptiveRiskLab.querySelector('#adaptive-risk-trained-bar');
  const currentBar = adaptiveRiskLab.querySelector('#adaptive-risk-current-bar');
  const status = adaptiveRiskLab.querySelector('#adaptive-risk-result');

  function renderAdaptiveRisk() {
    const percent = Number(mixture.value);
    const q = percent / 100;
    const trained = 2.25 - 2 * q;
    const current = 4 * q * (1 - q);
    mixtureLabel.value = `${percent}%`;
    trainedLabel.textContent = trained.toFixed(3);
    currentLabel.textContent = current.toFixed(3);
    trainedBar.value = trained;
    currentBar.value = current;
    if (trained < 1) status.textContent = 'The fixed trained readout beats the constant baseline.';
    else if (trained > 1) status.textContent = 'The constant baseline beats the fixed trained readout.';
    else status.textContent = 'The fixed trained readout and constant baseline tie.';
  }

  mixture.addEventListener('input', renderAdaptiveRisk);
  renderAdaptiveRisk();
  adaptiveRiskLab.hidden = false;
}

function initFactorFit(lab) {
  const setup = lab.querySelector('#factor-fit-setup');
  const reading = lab.querySelector('#factor-fit-reading');
  const cells = lab.querySelectorAll('[data-factor-result]');
  const choices = {
    'balanced-aligned': [0.5, 1, 0, 'Both factors fill their assigned coordinates.'],
    'balanced-sideways': [0.5, 0, 1, 'At 90°, all the energy moves to coordinates 2 and 4.'],
    'concentrated-aligned': [0.98, 1, 0, 'The factors occupy their assigned coordinates with unequal amplitudes.'],
    'concentrated-sideways': [0.98, 0, 1, 'At 90°, all the energy moves to coordinates 2 and 4.'],
    'concentrated-reversed': [0.98, -1, 0, 'Both factors retain their energy and point against the teacher.'],
    'first-only': [1, 1, 0, 'Only U is present. The known readout predicts zero for V.'],
    'single-signs': [null, 1, 0, 'Each product has zero direct energy. Multiplying the individual signs recovers both.'],
  };
  const worlds = Array.from({length: 16}, (_, world) =>
    [1, 2, 4, 8].map(bit => (world & bit) ? 1 : -1));
  const mean = values => values.reduce((sum, x) => sum + x, 0) / worlds.length;
  const dot = (left, right) => left.reduce((sum, x, i) => sum + x * right[i], 0);
  const error = (target, value) => target.reduce((sum, x, i) => sum + (x - value[i]) ** 2, 0);
  const format = value => (Math.abs(value) < 0.0005 ? '0.000' : value.toFixed(3).replace('-', '−'));

  function render() {
    const [share, cosine, sine, explanation] = choices[setup.value];
    const uScale = share === null ? 0 : Math.sqrt(share);
    const vScale = share === null ? 0 : Math.sqrt(1 - share);
    const project = (x, y, scale) => scale ? (cosine * x + sine * y) / scale : 0;
    const rows = worlds.map(([a, b, c, d]) => {
      const u = a * b;
      const v = c * d;
      const f = share === null ? [a / 2, b / 2, c / 2, d / 2] : [
        uScale * u * cosine, uScale * u * sine, vScale * v * cosine, vScale * v * sine,
      ];
      const [f1, f2, f3, f4] = f;
      const [readU, readV] = share === null ? [4 * f1 * f2, 4 * f3 * f4] : [
        project(f1, f2, uScale), project(f3, f4, vScale),
      ];
      const target = [u / Math.SQRT2, 0, v / Math.SQRT2, 0];
      const recovered = [readU / Math.SQRT2, 0, readV / Math.SQRT2, 0];
      return {u, v, f, target, recovered};
    });
    const energy = mode => rows[0].f.reduce((sum, _, i) =>
      sum + mean(rows.map(row => row[mode] * row.f[i])) ** 2, 0);
    const alignment = mean(rows.map(({f, target}) => dot(f, target)));
    const rawR2 = 1 - mean(rows.map(({f, target}) => error(target, f)));
    const recoveredR2 = 1 - mean(rows.map(({recovered, target}) => error(target, recovered)));
    const values = {
      uEnergy: Math.round(100 * energy('u')) + '%',
      vEnergy: Math.round(100 * energy('v')) + '%',
      alignment: format(alignment),
      rawR2: format(rawR2),
      recoveredR2: format(recoveredR2),
    };

    for (const cell of cells) cell.textContent = values[cell.dataset.factorResult];
    reading.textContent = explanation + ' Raw R² is ' + values.rawR2
      + '. The known readout gives R² ' + values.recoveredR2 + '.';
  }

  setup.addEventListener('change', render);
  render();
  lab.querySelector('#factor-fit-control').hidden = false;
}

const factorFitLab = document.getElementById('factor-fit-lab');
if (factorFitLab) initFactorFit(factorFitLab);

const transferOffsetLab = document.getElementById('transfer-offset-lab');
if (transferOffsetLab) {
  const slider = transferOffsetLab.querySelector('#transfer-offset');
  const label = transferOffsetLab.querySelector('output');
  const status = transferOffsetLab.querySelector('#transfer-offset-reading');
  const rows = [...transferOffsetLab.querySelectorAll('[data-offset-margins]')];
  const name = first => first ? 'First option' : 'Second option';

  function renderTransferOffset() {
    const offset = Number(slider.value);
    const shown = (offset > 0 ? '+' : '') + (offset / 10).toFixed(1).replace('-', '−');
    let matches = 0;
    for (const row of rows) {
      const [nativeGap, mirrorGap] = row.dataset.offsetMargins.split(',').map(Number);
      const native = offset <= nativeGap;
      const mirror = mirrorGap < offset;
      const pooled = mirrorGap <= nativeGap;
      row.cells[2].textContent = name(native);
      row.cells[3].textContent = name(mirror);
      if (native === pooled && mirror === pooled) matches += 1;
    }
    label.value = shown;
    slider.setAttribute('aria-valuetext', shown);
    const count = ['neither question', 'one of two questions', 'both questions'][matches];
    status.textContent = 'Offset ' + shown + ' works in both orders for ' + count + '.';
  }

  slider.addEventListener('input', renderTransferOffset);
  renderTransferOffset();
  transferOffsetLab.querySelector('#transfer-offset-control').hidden = false;
}

const parityStopLab = document.getElementById('parity-stop-lab');
if (parityStopLab) {
  const slider = parityStopLab.querySelector('#parity-bound');
  const output = parityStopLab.querySelector('output');
  const first = parityStopLab.querySelector('#parity-first-margin');
  const last = parityStopLab.querySelector('#parity-last-margin');
  const status = parityStopLab.querySelector('#parity-stop-reading');
  const showMargin = units => {
    const margin = units / 20;
    return (margin > 0 ? '+' : '') + margin.toFixed(2).replace('-', '−');
  };

  function renderParityStop() {
    const ticks = Number(slider.value);
    const bound = (ticks / 10).toFixed(1);
    output.value = bound;
    slider.setAttribute('aria-valuetext', bound);
    first.textContent = showMargin(20 - ticks);
    last.textContent = showMargin(80 - ticks);
    if (ticks < 20) {
      status.textContent = 'B stays ahead of both rivals. Three layouts suffice under this bound.';
    } else if (ticks === 20) {
      status.textContent = 'A can tie B and wins that tie. Read the remaining layouts.';
    } else {
      status.textContent = 'A can overtake B. Read the remaining layouts.';
    }
  }

  slider.addEventListener('input', renderParityStop);
  renderParityStop();
  parityStopLab.querySelector('#parity-bound-control').hidden = false;
}

const aliasValueLab = document.getElementById('alias-value-lab');
if (aliasValueLab) {
  const layout = aliasValueLab.querySelector('#alias-value-layout');
  const weight = aliasValueLab.querySelector('#alias-value-weight');
  const payload = aliasValueLab.querySelector('#alias-value-payload');
  const weightLabel = aliasValueLab.querySelector('#alias-value-weight-label');
  const result = aliasValueLab.querySelector('#alias-value-result');
  const slots = ['first', 'second'].map(slot => ({
    name: aliasValueLab.querySelector(`#alias-${slot}-name`),
    bit: aliasValueLab.querySelector(`#alias-${slot}-bit`),
    weight: aliasValueLab.querySelector(`#alias-${slot}-weight`)
  }));

  function showAliasRead() {
    const requested = Number(layout.value === 'second');
    const bits = [1, 0];
    if (payload.value === 'flipped') bits[requested] = 1 - bits[requested];
    const requestedWeight = Number(weight.value);
    const weights = slots.map((_, index) => index === requested ? requestedWeight : 100 - requestedWeight);
    for (const [index, slot] of slots.entries()) {
      slot.name.textContent = index === requested ? 'Lark' : 'Pine';
      slot.bit.textContent = bits[index];
      slot.weight.textContent = `${weights[index]}%`;
    }
    weightLabel.textContent = `${requestedWeight}%`;
    weight.setAttribute('aria-valuetext', weightLabel.textContent);
    const margin = 2 * (weights[0] * bits[0] + weights[1] * bits[1]) - 100;
    const printedMargin = ((margin > 0 ? '+' : '') + (margin / 100).toFixed(2)).replace('-', '−');
    if (margin === 0) {
      result.textContent = `Margin ${printedMargin}. The two possible answers tie.`;
      return;
    }
    const prediction = Number(margin > 0);
    const match = prediction === bits[requested] ? 'matching' : 'differing from';
    result.textContent = `Margin ${printedMargin}. The reader outputs ${prediction}, ${match} the requested bit.`;
  }

  layout.addEventListener('change', showAliasRead);
  weight.addEventListener('input', showAliasRead);
  payload.addEventListener('change', showAliasRead);
  showAliasRead();
  aliasValueLab.querySelector('#alias-value-controls').hidden = false;
}

const scalarProjectionLab = document.getElementById('scalar-projection-lab');
if (scalarProjectionLab) {
  const slider = scalarProjectionLab.querySelector('input');
  const output = scalarProjectionLab.querySelector('output');
  const status = scalarProjectionLab.querySelector('[aria-live]');
  const canvas = scalarProjectionLab.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const teal = '#75efd0';
  const missing = '#ffb19a';
  const muted = '#a8bbd1';
  const x = b => 150 + 99 * b;
  const y = s => 239 - 147 * s;
  const scale = value => 485 + 110 * value;
  const path = (points, color, width = 1) => {
    ctx.beginPath();
    for (const [index, [left, top]] of points.entries()) {
      if (index === 0) ctx.moveTo(left, top);
      else ctx.lineTo(left, top);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  };
  const point = (left, top, color) => {
    ctx.beginPath();
    ctx.arc(left, top, 5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  };
  const label = (value, left, top, color = muted) => {
    ctx.fillStyle = color;
    ctx.fillText(value, left, top);
  };
  const glyph = value => (Math.abs(value) < 0.0005 ? 0 : value).toFixed(3).replace('-', '−');

  function showScalarProjection() {
    const degrees = Number(slider.value);
    const angle = degrees * Math.PI / 180;
    const horizontal = Math.sin(angle);
    const vertical = Math.cos(angle);
    const min = Math.min(vertical, -horizontal, horizontal);
    const max = Math.max(vertical, -horizontal, horizontal);
    const endpoint = degrees === 0 || degrees === 180;
    output.value = degrees + '°';
    slider.setAttribute('aria-valuetext', degrees + ' degrees');
    status.textContent = 'Scalar interval [' + glyph(min) + ', ' + glyph(max) + ']. '
      + (endpoint ? 'Zero is an endpoint reached in the limit.' : 'Some finite query has scalar payoff zero.')
      + ' The joint write (0, 0) stays outside the teal region.';

    ctx.fillStyle = '#0e192c';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = '16px system-ui';
    label('Joint write (s, b)', 49, 46, '#f2f6fb');
    label('Scalar payoff', 375, 46, '#f2f6fb');
    label('s', 157, 80);
    label('b', 257, 244);
    path([[x(-1), y(0)], [x(0), y(1)], [x(1), y(0)], [x(-1), y(0)]], '#7086a1');
    path([[x(0), y(0)], [x(0), y(1)]], '#334864');

    ctx.beginPath();
    ctx.moveTo(x(-1), y(0));
    ctx.lineTo(x(0), y(1));
    ctx.lineTo(x(1), y(0));
    for (let tick = 100; tick >= -100; tick -= 1) {
      const b = tick / 100;
      ctx.lineTo(x(b), y((1 - b * b) / 2));
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(117,239,208,.23)';
    ctx.fill();
    ctx.strokeStyle = teal;
    ctx.lineWidth = 2;
    ctx.stroke();
    path([[x(0), y(0)], [x(0) + 44 * horizontal, y(0) - 44 * vertical]], '#f2f6fb', 2);
    point(x(0), y(0), missing);
    label('Missing (0, 0)', 95, 283, missing);

    path([[scale(-1), 156], [scale(1), 156]], '#7086a1', 2);
    path([[scale(min), 156], [scale(max), 156]], teal, 8);
    for (const tick of [-1, 0, 1]) {
      path([[scale(tick), 166], [scale(tick), 174]], muted);
      label(String(tick).replace('-', '−'), scale(tick) - (tick < 0 ? 7 : 5), 196);
    }
    point(scale(0), 156, missing);
    label('Projection of (0, 0)', 409, 224, missing);
  }

  if (ctx) {
    slider.addEventListener('input', showScalarProjection);
    showScalarProjection();
    scalarProjectionLab.hidden = false;
  }
}

const equalHeadEnvelopeLab = document.getElementById('equal-head-envelope-lab');
if (equalHeadEnvelopeLab) {
  const headCount = equalHeadEnvelopeLab.querySelector('#equal-head-count');
  const targetMean = equalHeadEnvelopeLab.querySelector('#equal-head-mean');
  const headLabel = equalHeadEnvelopeLab.querySelector('[for="equal-head-count"] output');
  const meanLabel = equalHeadEnvelopeLab.querySelector('[for="equal-head-mean"] output');
  const status = equalHeadEnvelopeLab.querySelector('[aria-live]');

  function showHeadEnvelope() {
    const count = Number(headCount.value);
    const mean = Number(targetMean.value);
    const ticks = Math.round(mean * 100);
    const fraction = (count * (100 + ticks) % 200) / 200;
    const gap = 2 * fraction * (1 - fraction) / count;
    headLabel.value = String(count);
    meanLabel.value = mean.toFixed(2).replace('-', '−');
    status.textContent = 'Minimum horizontal-key mass at this mean is ' + gap.toFixed(4)
      + '. The same value is the distance from the edge target to the joint write region.';
  }

  headCount.addEventListener('input', showHeadEnvelope);
  targetMean.addEventListener('input', showHeadEnvelope);
  showHeadEnvelope();
  equalHeadEnvelopeLab.hidden = false;
}

const rareKeyDoseLab = document.getElementById('rare-key-dose-lab');
if (rareKeyDoseLab) {
  const slider = rareKeyDoseLab.querySelector('input');
  const output = rareKeyDoseLab.querySelector('output');
  const status = rareKeyDoseLab.querySelector('[aria-live]');

  function showRareKeyDose() {
    const x = Number(slider.value);
    const stock = 1 / (1 + x ** 4);
    const edited = 1 / (1 + x ** 4 * Math.exp(-x - 1 / x ** 3));
    const editedPercent = edited > .9999995 ? 'over 99.9999%' : (100 * edited).toFixed(4) + '%';
    output.value = String(x);
    status.textContent = 'Score RMS ' + (1 / x).toFixed(4) + '. Rare-key probability grows from '
      + (100 * stock).toPrecision(4) + '% to ' + editedPercent + '.';
  }

  slider.addEventListener('input', showRareKeyDose);
  showRareKeyDose();
  rareKeyDoseLab.hidden = false;
}
