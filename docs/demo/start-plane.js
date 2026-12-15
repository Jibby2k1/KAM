(() => {
  const checkpoints = [{"step": 0, "positions": [[343.023, 38.084], [225.373, 262.445], [91.604, 47.472]], "share": 100.0, "length": 100.0, "left": 100.0}, {"step": 128, "positions": [[253.285, 96.27], [220.722, 153.077], [185.994, 98.653]], "share": 80.65, "length": 98.63, "left": 6.87}, {"step": 256, "positions": [[241.089, 103.915], [218.855, 139.284], [200.056, 104.801]], "share": 78.28, "length": 89.66, "left": 2.89}, {"step": 384, "positions": [[238.066, 105.656], [219.069, 136.186], [202.865, 106.158]], "share": 82.85, "length": 91.83, "left": 2.1}, {"step": 512, "positions": [[237.178, 106.238], [218.695, 134.835], [204.127, 106.927]], "share": 88.0, "length": 95.32, "left": 1.78}];
  const slider = document.getElementById('start-update');
  function show() {
    const c = checkpoints[Number(slider.value)];
    slider.setAttribute('aria-valuetext', c.step + ' updates');
    document.getElementById('start-number').textContent = c.step;
    c.positions.forEach(([x,y], i) => {
      const dot = document.getElementById('start-now-' + i);
      const track = document.getElementById('start-track-' + i);
      dot.setAttribute('cx', x);
      dot.setAttribute('cy', y);
      track.setAttribute('x2', x);
      track.setAttribute('y2', y);
    });
    document.getElementById('start-description').textContent =
      'Between-start variation is ' + c.length.toFixed(2) + '% of its initial size. The initial plane shows ' +
      c.left.toFixed(2) + '% of the current variation between starts.';
  }
  slider.addEventListener('input', show);
  show();
})();
