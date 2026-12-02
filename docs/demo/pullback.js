(() => {
  'use strict';

  function geometry(t, sign) {
    const imageLength = Math.hypot(1, t);
    const maximumSquaredStretch = (2 + t * t + Math.hypot(2, t * t)) / 2;
    const ratio = t / maximumSquaredStretch;
    const encoderAngle = Math.atan2(t, sign) * 180 / Math.PI;
    return {
      raw: [[1, 0], [0, 1]],
      encoder: [[1, 0], [sign, t]],
      rawAngle: 90,
      encoderAngle,
      cosine: sign / imageLength,
      // Rationalization keeps a small nonzero gap visible even near collinearity.
      gap: (t * t) / (imageLength * (1 + imageLength)),
      ratio,
      certificate: ratio * ratio,
      hasPositiveCertificate: t > 0,
    };
  }

  function frame(width, height) {
    const origin = [width / 2, height * .78];
    const scale = Math.min(width / 4, height * .30);
    return {
      origin,
      scale,
      endpoint: ([x, y]) => [origin[0] + scale * x, origin[1] - scale * y],
    };
  }

  function draw(ctx, vectors, angle) {
    const {width, height} = ctx.canvas;
    const {origin, scale, endpoint} = frame(width, height);
    const [x, y] = origin;
    ctx.fillStyle = '#0e192c';
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = '#63748e';
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(18, y);
    ctx.lineTo(width - 18, y);
    ctx.moveTo(x, 18);
    ctx.lineTo(x, height - 15);
    ctx.stroke();

    if (angle > 0) {
      ctx.strokeStyle = '#c8d4e4';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, scale / 3, -angle * Math.PI / 180, 0);
      ctx.stroke();
    }

    for (const [index, vector] of vectors.entries()) {
      const [endX, endY] = endpoint(vector);
      const direction = Math.atan2(endY - y, endX - x);
      ctx.strokeStyle = index === 0 ? '#87beee' : '#75efd0';
      ctx.lineWidth = index === 0 ? 4 : 2.5;
      ctx.setLineDash(index === 0 ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(endX, endY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      for (const arm of [-.5, .5]) {
        ctx.moveTo(endX, endY);
        ctx.lineTo(endX - 10 * Math.cos(direction + arm), endY - 10 * Math.sin(direction + arm));
      }
      ctx.stroke();
    }
    ctx.fillStyle = '#e5eefb';
    ctx.beginPath();
    ctx.arc(x, y, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }

  const angleText = value => Number(value.toFixed(2)) + '°';
  const numberText = value => value.toFixed(6).replace('-', '−');

  function init(lab) {
    const height = lab.querySelector('#pullback-height');
    const sign = lab.querySelector('#pullback-sign');
    const heightValue = lab.querySelector('#pullback-height-value');
    const status = lab.querySelector('#pullback-reading');
    const frames = lab.querySelector('.pullback-frames');
    const cells = lab.querySelectorAll('[data-pullback-result]');
    const canvases = lab.querySelectorAll('[data-pullback-canvas]');
    const contexts = Array.from(canvases, canvas => canvas.getContext('2d'));

    function render() {
      const t = Number(height.value);
      const result = geometry(t, Number(sign.value));
      heightValue.value = t.toFixed(2);
      for (const cell of cells) {
        const key = cell.dataset.pullbackResult;
        const format = key.endsWith('Angle') ? angleText : numberText;
        cell.textContent = format(result[key]);
      }
      const shownAngle = angleText(result.encoderAngle);
      status.textContent = result.hasPositiveCertificate
        ? 'Encoder angle ' + shownAngle + '. The certified lower bound rounds to '
          + numberText(result.certificate) + '.'
        : 'Encoder angle ' + shownAngle + '. The arrows share a line and the positive-stretch condition fails.';
      contexts.forEach((ctx, index) => {
        if (ctx) draw(ctx, index === 0 ? result.raw : result.encoder,
                      index === 0 ? result.rawAngle : result.encoderAngle);
      });
    }

    height.addEventListener('input', render);
    sign.addEventListener('change', render);
    render();
    lab.querySelector('.pullback-controls').hidden = false;
    if (contexts.every(Boolean)) frames.hidden = false;
  }

  if (typeof document !== 'undefined') {
    const lab = document.getElementById('gradient-pullback-lab');
    if (lab) init(lab);
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = {geometry, frame};
})();
