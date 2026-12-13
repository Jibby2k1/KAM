(() => {
  const el = id => document.getElementById('path-' + id)
  if (!el('model')) return
  const data = {
  "dotXSumB": [
    0,
    0.037754617968489904,
    0.0005214651344965535,
    0.03741453441615669
  ],
  "dotarXivB": [
    0,
    0.03299361201928174,
    4.253485081426778e-05,
    0.03349056777639291
  ],
  "dotXSumF": [
    0,
    0.051411211793742154,
    0.0006237184976891086,
    0.051099742318568064
  ],
  "dotarXivF": [
    0,
    0.04971551102694148,
    9.508666110260948e-05,
    0.05067335510210367
  ],
  "dotXSumT": [
    0,
    0.06242010334281955,
    0.0013271940416044157,
    0.06350724469412483
  ],
  "dotarXivT": [
    0,
    0.06042499019787815,
    0.0004331609258265934,
    0.060844721209181496
  ],
  "radialXSumB": [
    0,
    0.03711641529876819,
    0.000637982640147838,
    0.037062131632885346
  ],
  "radialarXivB": [
    0,
    0.031530528129892536,
    0.00010375470093406847,
    0.032499091952307164
  ],
  "radialXSumF": [
    0,
    0.050680192666059665,
    0.0006892378785155911,
    0.05103267293044084
  ],
  "radialarXivF": [
    0,
    0.04712794307772793,
    0.00021717122369809542,
    0.04859126735421615
  ],
  "radialXSumT": [
    0,
    0.05240726281125484,
    0.00098299120003695,
    0.05508576704629421
  ],
  "radialarXivT": [
    0,
    0.05661843500851025,
    0.00034831054794942786,
    0.05757563184274159
  ]
}
  function draw() {
    const v = data[el('model').value + el('source').value + el('arm').value]
    const s = el('skip').checked, a = el('att').checked
    for (const [id, flag, label] of [['s', s, 'Shortcut'], ['a', a, 'Attention']]) {
      el(id).setAttribute('stroke', flag ? '#bf5b1f' : '#53657f')
      el(id+'-label').textContent = label + (flag ? ' · edited' : ' · original')
    }
    const change = v[Number(s) + 2*Number(a)]
    el('readout').textContent = 'Output change of ' + (1000*change).toFixed(3) + ' millinats, or ' +
      (100*change/v[3]).toFixed(2) + '% of the change when both paths receive the edit.'
  }
  for (const x of ['model','source','arm','skip','att']) el(x).addEventListener('change',draw)
  draw()
})()
