(() => {
  const data = {"xsum": [[[160.2466, 160.969], [158.6603, 159.3748]], [[2608.2301, 883.0152], [2618.0135, 882.5077]], [[202.9533, 203.6918], [200.3456, 201.1196]]], "bills": [[[255.154, 253.3441], [248.8957, 246.5259]], [[59000.6885, 426.764], [62977.8603, 445.5357]], [[231.7741, 219.0794], [242.5799, 228.1444]]], "arxiv": [[[548.3178, 510.2314], [544.8965, 506.5249]], [[185.3813, 186.1309], [182.385, 183.1226]], [[195.0577, 195.7818], [193.0351, 193.7471]]], "c4": [[[242.6357, 243.1526], [239.9519, 240.479]], [[3168.7955, 937.7694], [3171.2607, 935.3198]], [[290.5735, 290.0714], [288.0862, 287.6687]]]};
  const el = id => document.getElementById("trainmix-"+id);
  if (!el("panel")) return;
  function update(){
    const panel = data[el("panel").value];
    const arm = Number(el("arm").value);
    const vs = panel.map(row => row[arm]);
    const max = Math.max(...vs.flat());
    for(let s=0;s<3;s++){
      for(let a=0;a<2;a++){
        const v=vs[s][a];
        el("bar"+s+a).setAttribute("width",String(340*v/max));
        el("num"+s+a).textContent=v.toFixed(2);
      }
    }
    const change=100*(1-vs[2][0]/Math.min(vs[0][0],vs[1][0]));
    el("explain").textContent="Before the prefix correction, mixing the training text "+(change>0?"lowered":"raised")+" perplexity by "+Math.abs(change).toFixed(2)+"% compared with the better single source on this panel.";
  }
  el("panel").addEventListener("change",update);
  el("arm").addEventListener("change",update);
  update();
})();
