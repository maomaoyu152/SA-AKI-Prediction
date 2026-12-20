/* Research use only. Keep the private model file off the web server.
 * The caller verifies the file's SHA-256 before passing its UTF-8 text to load().
 * This module uses no DOM, storage, network connections or dynamic code loading.
 */
(() => {
  'use strict';
  const VERSION = 'SA-AKI/v3.6/Direct144+Nine3101-3110-renal/browser-v1';
  const STATIC = ['age','male','dm','hf','ht','ckd','cirrhosis','bmi'];
  const CHANGE = ['l_SCr','l_BUN','v_MAP','l_lactate'];
  const LIMITS = {
    v_HR:[10,300], v_SBP:[20,350], v_DBP:[5,220], v_MAP:[10,250],
    v_RR:[1,100], v_SpO2:[10,100], v_Temp:[25,45], l_WBC:[.01,500],
    l_RBC:[.1,10], l_PLT:[1,2500], l_Hb:[1,30], l_RDW:[5,55],
    l_AG:[-10,80], l_lactate:[.1,50], l_SCr:[.1,40], l_PT:[2,300],
    l_PTT:[5,400], l_INR:[.3,50], l_albumin:[.1,8], l_BUN:[1,400],
    l_K:[1,12], l_Na:[90,200], l_TBil:[0,100], l_HCO3:[1,70],
    l_glucose:[5,2000], l_Cl:[50,160], l_pH:[6.4,8.1], l_pCO2:[5,250], l_Hct:[3,85]
  };
  const DYNAMIC = Object.keys(LIMITS);
  const f32 = Math.fround;
  const finite = Number.isFinite;
  const clip = (x, low, high) => Math.min(high, Math.max(low, x));
  const sigmoid = z => 1 / (1 + Math.exp(-clip(z,-80,80)));
  const has = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);
  const record = obj => obj !== null && typeof obj === 'object' && !Array.isArray(obj);
  const fail = message => { throw new Error(message); };

  // Only the exact frozen architecture can be interpreted. The JSON contains
  // numeric trees and base64-encoded little-endian arrays in C order.
  function unpack(text) {
    const invalid = () => fail('模型文件无效或版本不符 / Invalid model file or version.');
    if (typeof text !== 'string' || text.length !== 883872) invalid();
    let model;
    try { model = JSON.parse(text); } catch { invalid(); }
    if (!record(model) || Object.keys(model).length !== 3 || model.version !== VERSION ||
        !Array.isArray(model.trees) || model.trees.length !== 144 || !record(model.arrays)) invalid();
    function leaves(node, depth) {
      if (finite(node)) return 1;
      if (depth >= 3 || !Array.isArray(node) || node.length !== 4 ||
          !Number.isInteger(node[0]) || node[0] < 0 || node[0] >= 51 || !finite(node[1])) invalid();
      return leaves(node[2], depth+1) + leaves(node[3], depth+1);
    }
    const sizes = model.trees.map(tree => leaves(tree, 0));
    if (sizes.filter(n => n === 3).length !== 29 || sizes.filter(n => n === 4).length !== 115) invalid();

    const schema = {
      scale_fill:8, scale_sm:8, scale_sd:8, scale_center:29, scale_scale:29,
      tree_fill0:51, tree_b:2, kidney_fill:10, kidney_mean:10, kidney_scale:10, kidney_b:12
    };
    for (let seed=3101; seed<=3110; seed++) {
      const dimensions = {
        xw:29, xb:29, 'hw.weight':32*29, 'hw.bias':32,
        'rnn.weight_ih':96*116, 'rnn.weight_hh':96*32, 'rnn.bias_ih':96, 'rnn.bias_hh':96,
        'head.0.weight':16*40, 'head.0.bias':16, 'head.3.weight':16, 'head.3.bias':1
      };
      for (const [k, n] of Object.entries(dimensions)) schema[seed+'_'+k] = n;
    }
    if (Object.keys(model.arrays).length !== Object.keys(schema).length) invalid();
    const p = Object.create(null);
    for (const [key, n] of Object.entries(schema)) {
      const width = key.startsWith('kidney_') || key.startsWith('tree_') ? 8 : 4;
      const encoded = model.arrays[key];
      if (!has(model.arrays,key) || typeof encoded !== 'string' ||
          encoded.length !== Math.ceil(n*width/3)*4) invalid();
      let binary;
      try { binary = atob(encoded); } catch { invalid(); }
      if (binary.length !== n*width) invalid();
      const bytes = Uint8Array.from(binary, c => c.charCodeAt(0));
      const view = new DataView(bytes.buffer);
      const arr = width === 4 ? new Float32Array(n) : new Float64Array(n);
      for (let i=0; i<n; i++) {
        arr[i] = width === 4 ? view.getFloat32(i*4,true) : view.getFloat64(i*8,true);
        if (!finite(arr[i])) invalid();
      }
      if (['scale_sd','scale_scale','kidney_scale'].includes(key) && arr.some(x => x<=0)) invalid();
      p[key] = arr;
    }
    return {trees:model.trees,p};
  }

  function keys(obj, label, allowed, required=[]) {
    if (!record(obj) || Object.keys(obj).some(k => !allowed.includes(k)) ||
        required.some(k => !has(obj,k))) fail('字段不全或无效 / Check fields in '+label);
  }
  function number(value, key, low, high, optional=false, integer=false) {
    if (optional && value == null) return NaN;
    if (!finite(value) || value<low || value>high || (integer && !Number.isInteger(value))) {
      fail('请核对数值、范围及单位 / Check value, range and units for '+key+' ('+low+'–'+high+')');
    }
    return value;
  }

  function renalFeatures(r, hourly, first) {
    keys(r,'renal',['base','source','last','change','lag','n48','visible1'],
      ['base','source','n48','visible1']);
    const b = number(r.base,'base',.1,40);
    const src = r.source;
    if (!['hist','week','first'].includes(src))
      fail('请选择参考肌酐来源 / Select a reference creatinine source.');
    const a = number(r.last,'last',.1,40,true);
    const ch = number(r.change,'change',-39.9,39.9,true);
    const lag = number(r.lag,'lag',0,365*24+6,true);
    const n = number(r.n48,'n48',0,48*3600+1,false,true);
    const one = number(r.visible1,'visible1',0,1,false,true);
    const values = hourly.map(row => row.l_SCr).filter(v => v != null);
    if (src === 'first' && (!values.length || Math.abs((first.l_SCr ?? values[0])-b)>1e-5))
      fail('首值与参考肌酐不一致 / Check the first and reference creatinine values.');
    if (values.length && (!finite(a) || !finite(lag) || lag>6 || n<values.length))
      fail('请核对最近肌酐、时间和次数 / Check latest creatinine, timing and counts.');
    if (!finite(a)) {
      if (finite(lag) || finite(ch) || n || one)
        fail('无肌酐时请留空间隔和变化量，次数与分期填0 / Without creatinine leave lag and change blank, set count and stage to 0.');
    } else {
      if (!finite(lag) || (n>0) !== (lag<=48))
        fail('最近肌酐采样时间和次数不符 / Check creatinine sampling time and count.');
      if (n>=2 && !finite(ch))
        fail('多次采样需填写肌酐变化量 / Enter the creatinine change for repeated samples.');
      if (finite(ch) && (a-ch<.1-1e-6 || a-ch>40+1e-6))
        fail('请核对肌酐变化量和单位 / Check creatinine change and units.');
    }
    return [one,+!finite(a),Math.log(clip(b,.2,15)),Math.log(clip(a/b,.25,5)),
      clip(ch,-2,3),+!finite(ch),Math.log1p(clip(lag,0,72)),Math.log1p(n),+(src==='hist'),+(src==='first')];
  }

  function prepare(data) {
    keys(data,'payload',['static','hourly','counts','first','renal'],['static','hourly','renal']);
    let bytes;
    try { bytes = new TextEncoder().encode(JSON.stringify(data)).length; }
    catch { fail('输入格式有误 / Invalid input format.'); }
    if (!bytes || bytes>25000) fail('输入长度超限 / Input too large.');
    const {static:s,hourly,counts=Array.from({length:6},()=>({})),first={}} = data;
    keys(s,'static',STATIC,STATIC.slice(0,-1));
    const stat = Float32Array.of(number(s.age,'age',18,89,false,true),
      ...STATIC.slice(1,-1).map(k => number(s[k],k,0,1,false,true)), number(s.bmi,'bmi',.01,300,true));
    if (![hourly,counts].every(v => Array.isArray(v) && v.length===6))
      fail('请按顺序填写6小时数据 / Enter six hourly rows in order.');
    keys(first,'first',DYNAMIC);
    for (const k of Object.keys(first)) number(first[k],'first '+k,...LIMITS[k]);
    const x = [], n = [], last = new Float32Array(29).fill(NaN);
    for (let i=0; i<6; i++) {
      keys(hourly[i],'hourly',DYNAMIC);
      keys(counts[i],'counts',DYNAMIC);
      x[i] = new Float32Array(29);
      n[i] = new Float32Array(29);
      for (let j=0; j<29; j++) {
        const k = DYNAMIC[j];
        x[i][j] = number(hourly[i][k],k,...LIMITS[k],true);
        const observed = finite(x[i][j]);
        n[i][j] = number(has(counts[i],k) ? counts[i][k] : +observed,k+' count',0,3601,false,true);
        if (observed !== (n[i][j]>0))
          fail('测量值与次数不匹配 / Value and count do not match at h'+(i+1)+' '+k);
        if (observed) last[j] = x[i][j];
      }
    }
    if (!last.some(finite)) fail('请至少填写一项逐时测量 / Enter at least one hourly measurement.');
    const changes = CHANGE.map(k => {
      const j = DYNAMIC.indexOf(k);
      const hours = [0,1,2,3,4,5].filter(i => finite(x[i][j]));
      if (hours.length<2) return NaN;
      const i = hours[0];
      if (n[i][j]>1 && first[k]==null)
        fail('首小时内有多次测量，请补充首值 / Enter the first measurement for '+k);
      const v = f32(first[k] ?? x[i][j]);
      if (n[i][j]===1 && v!==x[i][j])
        fail('首值与逐时记录不符 / First value disagrees with hourly record for '+k);
      return f32(last[j]-v);
    });
    const renal = renalFeatures(data.renal,hourly,first);
    return {stat,x,n,renal,tree:[...stat,...last,...changes,...renal]};
  }

  function scoreTree(trees, p, tree) {
    const features = tree.map((v,i) => finite(v) ? v : p.tree_fill0[i]);
    let logit = 0;
    for (const root of trees) {
      let node = root;
      while (Array.isArray(node)) node = features[node[0]]<=node[1] ? node[2] : node[3];
      logit += node;
    }
    const limit = Math.log((1-1e-10)/1e-10);
    return sigmoid(p.tree_b[0]+p.tree_b[1]*clip(logit,-limit,limit));
  }

  function networkInputs(stat,x,n,p) {
    const s = stat.map((v,j) => f32((finite(v)?v:p.scale_fill[j])-p.scale_sm[j])/p.scale_sd[j]);
    const elapsed = new Float32Array(29).fill(1);
    const hours = x.map((row,i) => {
      const v = row.map((a,j) => finite(a) ? f32(a-p.scale_center[j])/p.scale_scale[j] : 0);
      const m = row.map(a => +finite(a));
      const d = elapsed.map(a => a/6);
      const counts = n[i].map(a => Math.log1p(a));
      for (let j=0; j<29; j++) elapsed[j] = m[j] ? 1 : elapsed[j]+1;
      return {v,m,d,counts};
    });
    return {s,hours};
  }

  // Matrices are flattened by row. Round GEMV results and intermediate states
  // to float32 as in the reference network. Calibration uses double precision.
  function affine(weight, bias, vector) {
    const y = new Float32Array(bias.length);
    for (let i=0, k=0; i<y.length; i++) {
      let dot = 0;
      for (let j=0; j<vector.length; j++) dot += weight[k++]*vector[j];
      y[i] = f32(dot) + bias[i];
    }
    return y;
  }

  function network(seed,p,{s,hours}) {
    const get = name => p[seed+'_'+name];
    const layer = (name,v) => affine(get(name+'.weight'),get(name+'.bias'),v);
    const gate = (name,v) => affine(get('rnn.weight_'+name),get('rnn.bias_'+name),v);
    const h = new Float32Array(32), last = new Float32Array(29), u = new Float32Array(116);
    const xw = get('xw'), xb = get('xb');
    for (const {v,m,d,counts} of hours) {
      for (let j=0; j<29; j++) {
        const dx = f32(Math.exp(-Math.max(f32(f32(xw[j]*d[j])+xb[j]),0)));
        if (m[j]) last[j] = v[j];
        u[j] = m[j] ? v[j] : dx*last[j];
      }
      u.set(m,29);
      u.set(d,58);
      u.set(counts,87);
      const decay = layer('hw',d);
      for (let j=0; j<32; j++) h[j] *= f32(Math.exp(-Math.max(decay[j],0)));
      const input = gate('ih',u), hidden = gate('hh',h);
      for (let j=0; j<32; j++) {
        const reset = f32(sigmoid(f32(input[j]+hidden[j])));
        const update = f32(sigmoid(f32(input[32+j]+hidden[32+j])));
        const proposed = f32(Math.tanh(f32(input[64+j]+f32(reset*hidden[64+j]))));
        h[j] = proposed + f32(update*f32(h[j]-proposed));
      }
    }
    const hidden = layer('head.0',[...h,...s]).map(a => Math.max(a,0));
    return sigmoid(layer('head.3',hidden)[0]);
  }

  function load(text) {
    const {trees,p} = unpack(text);
    return data => {
      const {stat,x,n,renal,tree} = prepare(data);
      const lightgbm = scoreTree(trees,p,tree);
      const inputs = networkInputs(stat,x,n,p);
      let sum = 0;
      for (let seed=3101; seed<=3110; seed++) sum += network(seed,p,inputs);
      const mean = clip(sum/10,1e-10,1-1e-10);
      const b = p.kidney_b;
      const adjustment = renal.reduce((total,v,i) => {
        const z = ((finite(v)?v:p.kidney_fill[i])-p.kidney_mean[i])/p.kidney_scale[i];
        return total + z*b[i+2];
      },0);
      const gru = sigmoid(b[0]+b[1]*Math.log(mean/(1-mean))+adjustment);
      if (!finite(lightgbm) || !finite(gru)) fail('预测失败 / Non-finite model output.');
      return {lightgbm,gru};
    };
  }
  window.AkiEngine = Object.freeze({load});
})();
