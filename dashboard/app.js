const NS = 'http://www.w3.org/2000/svg';
const V = n => `var(--${n})`;
const FAM = { boosted: V('s1'), linear: V('s2'), in_context: V('s3'), other: V('muted') };
const FAM_NAME = { boosted: 'Gradient-boosted trees', linear: 'Logistic regression', in_context: 'In-context learners', other: 'Other classic models' };
const pct = v => (v * 100).toFixed(1) + '%';
const f2 = v => v.toFixed(2), f3 = v => v.toFixed(3);
const sgn = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(3);
const lin = (d, r) => v => r[0] + (v - d[0]) / (d[1] - d[0]) * (r[1] - r[0]);
const dark = () => document.documentElement.dataset.theme === 'dark';
const draws = [];

const el = (tag, a, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const k in a) k === 'fill' || k === 'stroke' ? e.style[k] = a[k] : e.setAttribute(k, a[k]);
  parent && parent.append(e);
  return e;
};
const txt = (p, x, y, s, a = {}) => { const e = el('text', { x, y, ...a }, p); e.textContent = s; return e; };
const width = host => host.clientWidth || 924;
const canvas = (host, w, h) => { host.textContent = ''; return el('svg', { viewBox: `0 0 ${w} ${h}` }, host); };

const tipEl = document.getElementById('tip');
function bindTip(node, fn) {
  const show = e => {
    const t = fn(e);
    tipEl.textContent = '';
    const h = document.createElement('div'); h.className = 'h'; h.textContent = t.h; tipEl.append(h);
    for (const [c, name, val] of t.rows) {
      const d = document.createElement('div');
      if (c) { const i = document.createElement('i'); i.style.borderColor = c; d.append(i); }
      d.append(name);
      const b = document.createElement('b'); b.textContent = val; d.append(b);
      tipEl.append(d);
    }
    const x = e.clientX + 14, y = e.clientY + 14;
    tipEl.style.transform = `translate(${Math.min(x, innerWidth - tipEl.offsetWidth - 8)}px,${Math.min(y, innerHeight - tipEl.offsetHeight - 8)}px)`;
    tipEl.style.opacity = 1;
  };
  const hide = () => { tipEl.style.opacity = 0; };
  node.addEventListener('pointermove', show);
  node.addEventListener('pointerleave', hide);
  node.addEventListener('focus', () => { const b = node.getBoundingClientRect(); show({ clientX: b.x + b.width / 2, clientY: b.y + b.height / 2 }); });
  node.addEventListener('blur', hide);
}
const hitDot = (p, x, y, tip, r = 12) => {
  const c = el('circle', { cx: x, cy: y, r, fill: 'transparent', tabindex: 0, class: 'mark' }, p);
  bindTip(c, () => tip);
  return c;
};

function frame(host, o) {
  const [mt, mr, mb, ml] = o.m, w = o.w, h = o.h;
  const s = canvas(host, w, h);
  const X = o.x && lin(o.x.d, [ml, w - mr]), Y = o.y && lin(o.y.d, [h - mb, mt]);
  if (o.y) for (const t of o.y.t) {
    el('line', { x1: ml, x2: w - mr, y1: Y(t), y2: Y(t), stroke: V('grid') }, s);
    txt(s, ml - 8, Y(t) + 4, o.y.f(t), { 'text-anchor': 'end', class: 'num' });
  }
  if (o.x) for (const t of o.x.t) {
    if (o.gx) el('line', { x1: X(t), x2: X(t), y1: mt, y2: h - mb, stroke: V('grid') }, s);
    txt(s, X(t), h - mb + 18, (o.x.tick || o.x.f)(t), { 'text-anchor': 'middle', class: 'num' });
  }
  el('line', { x1: ml, x2: w - mr, y1: h - mb, y2: h - mb, stroke: V('axis') }, s);
  if (o.x.title) txt(s, (ml + w - mr) / 2, h - 4, o.x.title, { 'text-anchor': 'middle' });
  if (o.y && o.y.title) txt(s, ml, mt - 14, o.y.title);
  return { s, X, Y, ml, mr, mt, mb, w, h };
}

function line(host, o) {
  const w = o.w || width(host), h = o.h || 300;
  const F = frame(host, { w, h, m: o.m || [24, 70, 36, 46], x: o.x, y: o.y, gx: false });
  const { s, X, Y } = F;
  for (const b of o.bands || []) {
    el('rect', { x: X(b.x0 - .5), y: F.mt, width: X(b.x1 + .5) - X(b.x0 - .5), height: h - F.mb - F.mt, fill: V('ink'), opacity: .045 }, s);
    txt(s, X(b.x0 - .5) + 6, F.mt + 12, b.label);
  }
  if (o.diag) el('line', { x1: X(o.x.d[0]), y1: Y(o.x.d[0]), x2: X(o.x.d[1]), y2: Y(o.x.d[1]), stroke: V('axis') }, s);
  if (o.ref !== undefined) el('line', { x1: F.ml, x2: w - F.mr, y1: Y(o.ref), y2: Y(o.ref), stroke: V('axis') }, s);
  for (const r of o.series) {
    const d = r.pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('');
    el('path', { d, fill: 'none', stroke: r.color, 'stroke-width': r.w || 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, s);
    const last = r.pts[r.pts.length - 1];
    if (r.dots) for (const p of r.pts) el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: r.color, stroke: V('surface'), 'stroke-width': 2 }, s);
    else if (r.end !== false) el('circle', { cx: X(last[0]), cy: Y(last[1]), r: 4, fill: r.color, stroke: V('surface'), 'stroke-width': 2 }, s);
    if (r.label) txt(s, X(last[0]) + 10, Y(last[1]) + 4, r.label, { class: 'strong' });
    if (o.cross === false) for (const p of r.pts) hitDot(s, X(p[0]), Y(p[1]), { h: r.name, rows: [[r.color, o.x.name, o.x.f(p[0])], [r.color, o.y.name, o.y.f(p[1])]] });
  }
  if (o.cross === false) return F;
  const xs = [...new Set(o.series.flatMap(r => r.pts.map(p => p[0])))].sort((a, b) => a - b);
  const v = el('line', { y1: F.mt, y2: h - F.mb, stroke: V('ink2'), opacity: 0 }, s);
  const pad = el('rect', { x: F.ml, y: F.mt, width: w - F.ml - F.mr, height: h - F.mt - F.mb, fill: 'transparent', tabindex: 0, class: 'mark' }, s);
  let at = 0;
  const near = e => {
    const r = s.getBoundingClientRect(), px = (e.clientX - r.x) * w / r.width;
    at = xs.reduce((b, x) => Math.abs(X(x) - px) < Math.abs(X(b) - px) ? x : b);
    v.setAttribute('x1', X(at)); v.setAttribute('x2', X(at)); v.style.opacity = 1;
  };
  bindTip(pad, e => {
    if (e.target) near(e);
    const rows = o.series.flatMap(r => { const p = r.pts.find(q => q[0] === at); return p ? [[r.color, r.name, o.y.f(p[1]), p[1]]] : []; })
      .sort((a, b) => b[3] - a[3]).slice(0, o.tipN || 99);
    return { h: o.x.f(at), rows };
  });
  pad.addEventListener('pointerleave', () => { v.style.opacity = 0; });
  pad.addEventListener('keydown', e => {
    const i = xs.indexOf(at) + (e.key === 'ArrowRight') - (e.key === 'ArrowLeft');
    if (xs[i] === undefined) return;
    at = xs[i]; v.setAttribute('x1', X(at)); v.setAttribute('x2', X(at)); v.style.opacity = 1;
    pad.dispatchEvent(new Event('focus'));
  });
  return F;
}

function dots(host, o) {
  const rh = 24, [mt, mr, mb, ml] = o.m, w = o.w, h = mt + o.rows.length * rh + mb;
  const F = frame(host, { w, h, m: [mt, mr, mb, ml], x: o.x, gx: true });
  const { s, X } = F;
  if (o.title) txt(s, ml, mt - 16, o.title, { class: 'strong' });
  if (o.ref !== undefined) el('line', { x1: X(o.ref), x2: X(o.ref), y1: mt, y2: h - mb, stroke: V('ink2') }, s);
  o.rows.forEach((r, i) => {
    const y = mt + i * rh + rh / 2;
    el('line', { x1: ml, x2: w - mr, y1: y, y2: y, stroke: V('grid') }, s);
    if (ml > 60) txt(s, ml - 10, y + 4, r.label, { 'text-anchor': 'end', class: r.strong ? 'strong' : '' });
    const xs = r.pts.map(p => X(p.x));
    if (r.pts.length > 1) el('line', { x1: Math.min(...xs), x2: Math.max(...xs), y1: y, y2: y, stroke: V('ink2'), 'stroke-width': 1.5 }, s);
    for (const p of r.pts) {
      if (p.lo !== undefined) {
        el('line', { x1: X(p.lo), x2: X(p.hi), y1: y, y2: y, stroke: p.color, 'stroke-width': 2 }, s);
        for (const e of [p.lo, p.hi]) el('line', { x1: X(e), x2: X(e), y1: y - 4, y2: y + 4, stroke: p.color, 'stroke-width': 2 }, s);
      }
      el('circle', { cx: X(p.x), cy: y, r: p.r || 5, fill: p.hollow ? V('surface') : p.color, stroke: p.hollow ? p.color : V('surface'), 'stroke-width': 2 }, s);
      hitDot(s, X(p.x), y, p.tip);
    }
  });
}

function heat(host, o) {
  const cw = o.cw, ch = 22, [mt, mr, mb, ml] = o.m, w = ml + o.cols.length * cw + mr, h = mt + o.rows.length * ch + mb;
  const s = canvas(host, w, h);
  const [lo, hi] = o.d;
  o.cols.forEach((c, j) => txt(s, ml + j * cw + cw / 2, mt - 8, c, { 'text-anchor': 'middle' }));
  o.rows.forEach((r, i) => {
    txt(s, ml - 8, mt + i * ch + ch / 2 + 4, r, { 'text-anchor': 'end', class: r === o.hl ? 'strong' : '' });
    o.cols.forEach((c, j) => {
      const v = o.val(r, c);
      if (v === null) return;
      const p = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
      const x = ml + j * cw, y = mt + i * ch;
      const cell = el('rect', { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, fill: `color-mix(in oklab, var(--seq-hi) ${(p * 100).toFixed(0)}%, var(--seq-lo))`, tabindex: 0, class: 'mark' }, s);
      bindTip(cell, () => ({ h: `${r}, ${c}`, rows: [[null, o.name, o.f(v)]] }));
      if (v >= o.labelMin) txt(s, x + cw / 2, y + ch / 2 + 4, o.f(v), { 'text-anchor': 'middle', class: 'num', fill: p > .55 ? (dark() ? '#0b0b0b' : '#ffffff') : V('ink') });
    });
  });
}

function bars(host, o) {
  const w = o.w || width(host), h = o.h || 300, F = frame(host, { w, h, m: [28, 10, 40, 46], x: { d: [0, o.groups.length], t: [], f: String }, y: o.y });
  const { s, Y } = F, gw = (w - F.ml - F.mr) / o.groups.length, n = o.groups[0].bars.length;
  const bw = Math.min(24, gw * .7 / n);
  o.groups.forEach((g, i) => {
    const cx = F.ml + gw * (i + .5);
    txt(s, cx, h - F.mb + 18, g.label, { 'text-anchor': 'middle' });
    g.bars.forEach((b, k) => {
      const x = cx + (k - n / 2) * (bw + 2), y = Y(b.v), r = Math.min(4, bw / 2), y0 = Y(0);
      const d = b.v === 0 ? `M${x} ${y0}h${bw}` : `M${x} ${y0}V${y + r}a${r} ${r} 0 0 1 ${r} ${-r}h${bw - 2 * r}a${r} ${r} 0 0 1 ${r} ${r}V${y0}z`;
      const m = el('path', { d, fill: b.color, stroke: b.v === 0 ? b.color : 'none', 'stroke-width': 2, tabindex: 0, class: 'mark' }, s);
      bindTip(m, () => b.tip);
      txt(s, x + bw / 2, y - 6, o.y.f(b.v), { 'text-anchor': 'middle', class: 'num strong' });
    });
  });
}

function tableOf(host, head, rows, sortable) {
  host.textContent = '';
  const t = document.createElement('table'), tr = document.createElement('tr');
  head.forEach((h, i) => { const th = document.createElement('th'); th.textContent = h; if (sortable) { th.dataset.k = i; th.tabIndex = 0; } tr.append(th); });
  const thead = document.createElement('thead'); thead.append(tr); t.append(thead);
  const tb = document.createElement('tbody');
  for (const r of rows) { const row = document.createElement('tr'); for (const c of r) { const td = document.createElement('td'); td.textContent = c; row.append(td); } tb.append(row); }
  t.append(tb); host.append(t);
  return t;
}

function legend(f, items) {
  const d = f.querySelector('.legend');
  if (!d) return;
  d.textContent = '';
  for (const [kind, c, name] of items) {
    const span = document.createElement('span'), i = document.createElement('i');
    i.className = kind; i.style[kind === 'dot' ? 'background' : 'borderColor'] = c;
    span.append(i, name); d.append(span);
  }
}

function fig(id, draw, table, legendItems) {
  const f = document.getElementById(id), host = f.querySelector('.chart');
  const view = document.createElement('div'); view.className = 'tablev'; view.hidden = true;
  tableOf(view, table.head, table.rows);
  const b = document.createElement('button'); b.textContent = 'Table';
  b.onclick = () => { view.hidden = !view.hidden; host.hidden = !view.hidden; b.textContent = view.hidden ? 'Table' : 'Chart'; };
  const tools = document.createElement('div'); tools.className = 'tools'; tools.append(b);
  f.prepend(tools); host.after(view);
  if (legendItems) legend(f, legendItems);
  draws.push(() => draw(host));
}

const M = DATA.metrics, R = DATA.runs;
const runName = r => R[r.run].label + (R[r.run].family === 'in_context' ? (r.eval === 'sample' ? ' · 5k sample' : ' · full test') : '');
const famColor = r => FAM[R[r.run].family];
const metric = (split, seg) => M.filter(r => r.split === split && r.segment === seg);
const FYS = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010];
const FYAXIS = { d: [2000.5, 2010.5], t: FYS, f: v => `FY${v}`, tick: v => `\u2019${String(v).slice(2)}`, name: 'Year', title: 'Approval fiscal year' };
const SPLIT_BANDS = [{ x0: 2001, x1: 2004, label: 'train (in-sample)' }, { x0: 2005, x1: 2005, label: 'val' }, { x0: 2006, x1: 2010, label: 'test' }];
const famLegend = ['boosted', 'linear', 'other', 'in_context'].map(k => ['dot', FAM[k], FAM_NAME[k]]);
const ticks = (a, b, s) => Array.from({ length: Math.round((b - a) / s) + 1 }, (_, i) => +(a + i * s).toFixed(4));

const testAll = metric('test', 'all'), valAll = metric('val', 'all');
const byAuc = [...testAll].sort((a, b) => b.roc_auc - a.roc_auc);
const valOf = r => valAll.find(v => v.run === r.run).roc_auc;
fig('f-auc', host => dots(host, {
  w: width(host), m: [20, 24, 46, 250], x: { d: [.5, .76], t: ticks(.5, .75, .05), f: f2, title: 'ROC AUC' },
  rows: byAuc.map(r => ({
    label: runName(r), strong: r.run === 'c_xgboost',
    pts: [{ x: valOf(r), color: V('ink'), r: 3, tip: { h: runName(r), rows: [[V('ink'), 'Validation AUC', f3(valOf(r))]] } },
      { x: r.roc_auc, color: famColor(r), hollow: r.eval === 'sample', tip: { h: runName(r), rows: [[famColor(r), 'Test AUC', f3(r.roc_auc)], [V('ink'), 'Validation AUC', f3(valOf(r))], [null, 'Scored loans', r.n_loans.toLocaleString()]] } }],
  })),
}), { head: ['Run', 'Eval', 'Val AUC', 'Test AUC'], rows: byAuc.map(r => [runName(r), r.eval, f3(valOf(r)), f3(r.roc_auc)]) },
[...famLegend, ['dot', V('ink'), 'Small dark dot: validation (FY2005)'], ['ring', V('ink2'), 'Open ring: 5,000-loan sample']]);

fig('f-level', host => dots(host, {
  w: width(host), m: [20, 24, 46, 250], x: { d: [0, .45], t: ticks(0, .4, .1), f: v => (v * 100).toFixed(0) + '%', title: 'Mean predicted default probability, test FY2006-10' },
  ref: testAll[0].default_rate,
  rows: byAuc.map(r => ({
    label: runName(r), strong: r.run === 'c_xgboost',
    pts: [{ x: r.mean_pred, color: famColor(r), hollow: r.eval === 'sample', tip: { h: runName(r), rows: [[famColor(r), 'Predicted', pct(r.mean_pred)], [V('ink2'), 'Actual', pct(r.default_rate)]] } }],
  })),
}), { head: ['Run', 'Mean predicted', 'Actual'], rows: byAuc.map(r => [runName(r), pct(r.mean_pred), pct(r.default_rate)]) });

const cal = DATA.calibration.filter(r => r.run === 'c_xgboost');
const METHODS = { none: 'None', platt: 'Platt', isotonic: 'Isotonic', prior_shift_em: 'EM prior', prior_shift_oracle: 'Oracle prior' };
const rel = DATA.reliability.filter(r => r.run === 'c_xgboost');
const relSeries = [['none', V('s1')], ['platt', V('s2')], ['isotonic', V('s3')]];
fig('f-rel', host => line(host, {
  cross: false, diag: true, h: 340, m: [24, 16, 44, 46],
  x: { d: [0, .7], t: ticks(0, .6, .2), f: v => (v * 100).toFixed(0) + '%', name: 'Predicted', title: 'Mean predicted probability, ten equal-size bins' },
  y: { d: [0, .7], t: ticks(0, .6, .2), f: v => (v * 100).toFixed(0) + '%', name: 'Observed', title: 'Observed default rate' },
  series: relSeries.map(([m, c]) => ({ name: METHODS[m], color: c, dots: true, pts: rel.filter(r => r.method === m).map(r => [r.mean_pred, r.obs_rate]) })),
}), { head: ['Method', 'Bin', 'Mean predicted', 'Observed'], rows: rel.map(r => [METHODS[r.method], r.bin, pct(r.mean_pred), pct(r.obs_rate)]) },
relSeries.map(([m, c]) => ['line', c, METHODS[m]]));

fig('f-ece', host => bars(host, {
  h: 340, y: { d: [0, .3], t: ticks(0, .3, .1), f: f2, title: 'Expected calibration error' },
  groups: cal.map(r => ({ label: METHODS[r.method], bars: [{ v: r.ece, color: V('s1'), tip: { h: METHODS[r.method], rows: [[null, 'ECE', f3(r.ece)], [null, 'Mean prediction', pct(r.mean_pred)], [null, 'Brier', f3(r.brier)], ...(r.est_prior === null ? [] : [[null, 'Estimated prior', pct(r.est_prior)]])] } }] })),
}), { head: ['Method', 'ECE', 'Brier', 'Mean prediction', 'Estimated prior'], rows: cal.map(r => [METHODS[r.method], f3(r.ece), f3(r.brier), pct(r.mean_pred), r.est_prior === null ? '' : pct(r.est_prior)]) });

const yr = DATA.default_rate_by_year.filter(r => r.segment === 'all');
const yserie = (name, key, color, label, w) => ({ name, color, w, label, pts: yr.map(r => [r.fy, r[key]]) });
fig('f-year-auc', host => line(host, {
  h: 320, bands: SPLIT_BANDS, m: [26, 96, 46, 46], x: FYAXIS, y: { d: [.45, .85], t: ticks(.5, .8, .1), f: f2, name: 'AUC', title: 'ROC AUC' },
  series: [yserie('XGBoost', 'auc_xgb', V('s1'), `XGBoost ${f2(yr.at(-1).auc_xgb)}`), yserie('Logistic regression', 'auc_lr', V('s2'), `Logistic ${f2(yr.at(-1).auc_lr)}`)],
}), { head: ['FY', 'Split', 'XGBoost AUC', 'Logistic AUC'], rows: yr.map(r => [r.fy, r.split, f3(r.auc_xgb), f3(r.auc_lr)]) },
[['line', V('s1'), 'XGBoost'], ['line', V('s2'), 'Logistic regression']]);

fig('f-year-rate', host => line(host, {
  h: 320, bands: SPLIT_BANDS, m: [26, 16, 46, 46], x: FYAXIS, y: { d: [0, .5], t: ticks(0, .5, .1), f: v => (v * 100).toFixed(0) + '%', name: 'Rate', title: 'Default rate' },
  series: [yserie('Actual', 'default_rate', V('ink'), null, 2.5), yserie('XGBoost predicted', 'mean_pred_xgb', V('s1')), yserie('Logistic predicted', 'mean_pred_lr', V('s2'))],
}), { head: ['FY', 'Actual', 'XGBoost mean pred.', 'Logistic mean pred.'], rows: yr.map(r => [r.fy, pct(r.default_rate), pct(r.mean_pred_xgb), pct(r.mean_pred_lr)]) },
[['line', V('ink'), 'Actual'], ['line', V('s1'), 'XGBoost predicted'], ['line', V('s2'), 'Logistic predicted']]);

function panels(host, o) {
  host.textContent = '';
  const lw = o.labelW, pw = Math.floor((width(host) - lw) / o.panels.length), wrap = document.createElement('div');
  wrap.className = 'row'; host.append(wrap);
  o.panels.forEach((p, i) => {
    const cell = document.createElement('div'); cell.style.width = (i ? pw : pw + lw) + 'px'; wrap.append(cell);
    dots(cell, { w: i ? pw : pw + lw, m: [34, 24, 34, i ? 16 : lw + 16], x: o.x, title: p.title, ref: o.ref, rows: p.rows });
  });
}
const BOOT = DATA.bootstrap.filter(r => r.reference === 'c_xgboost');
const bootRuns = [...new Set(BOOT.map(r => r.run))];
const bootAt = (run, seg) => BOOT.find(r => r.run === run && r.segment === seg);
const evalOf = run => M.find(r => r.run === run);
const bootOrder = [...bootRuns].sort((a, b) => bootAt(b, 'FY2010').diff - bootAt(a, 'FY2010').diff);
const BOOT_SEGS = ['FY2006', 'FY2007', 'FY2008', 'FY2009', 'FY2010'];
fig('f-boot', host => panels(host, {
  labelW: 230, ref: 0, x: { d: [-.15, .22], t: [0, .2], f: v => (v > 0 ? '+' : '') + v.toFixed(1) },
  panels: BOOT_SEGS.map(seg => ({ title: seg, rows: bootOrder.map(run => { const b = bootAt(run, seg), r = evalOf(run), c = FAM[R[run].family]; return { label: runName(r), pts: [{ x: b.diff, lo: b.lo, hi: b.hi, color: c, hollow: r.eval === 'sample', tip: { h: `${runName(r)}, ${seg}`, rows: [[c, 'AUC minus XGBoost', sgn(b.diff)], [null, '95% interval', `${sgn(b.lo)} to ${sgn(b.hi)}`], [null, 'Loans', b.n.toLocaleString()]] } }] }; }) })),
}), { head: ['Run', 'Segment', 'AUC difference', 'Low', 'High', 'Loans'], rows: BOOT.filter(r => BOOT_SEGS.includes(r.segment)).map(r => [runName(evalOf(r.run)), r.segment, sgn(r.diff), sgn(r.lo), sgn(r.hi), r.n]) },
famLegend);

const SBA = DATA.sba_share_population, SBA_V = [.5, .75, .85, .9, 1];
const PER = [['FY2001-08', V('muted'), 'FY2001-08'], ['FY2009-10', V('ink'), 'FY2009-10']];
fig('f-sba', host => bars(host, {
  h: 320, y: { d: [0, .5], t: ticks(0, .5, .1), f: v => (v * 100).toFixed(0) + '%', title: 'Default rate' },
  groups: SBA_V.map(v => ({ label: `${(v * 100).toFixed(0)}% guaranteed`, bars: PER.map(([p, c]) => { const r = SBA.find(q => q.period === p && q.sba_share === v) || { default_rate: 0, loans: 0, median_term: null }; return { v: r.default_rate, color: c, tip: { h: `${(v * 100).toFixed(0)}% guaranteed, ${p}`, rows: [[c, 'Default rate', pct(r.default_rate)], [null, 'Loans', r.loans.toLocaleString()]] } }; }) })),
}), { head: ['Period', 'sba_share', 'Loans', 'Default rate', 'Median term (months)'], rows: SBA.map(r => [r.period, r.sba_share, r.loans.toLocaleString(), pct(r.default_rate), r.median_term]) },
PER.map(([, c, n]) => ['dot', c, n]));

const GQ = DATA.guarantee_by_quarter, QS = [...new Set(GQ.map(r => r.quarter))].sort();
const GQ_LEVELS = [[1, V('ink'), '100% guaranteed'], [.9, V('muted'), '90% guaranteed']];
const qSeries = GQ_LEVELS.map(([v, c, name]) => ({ name, color: c, label: name, pts: GQ.filter(r => r.sba_share === v).map(r => [QS.indexOf(r.quarter), r.share_at_most_35k]) }));
fig('f-arc', host => line(host, {
  h: 300, m: [26, 120, 46, 50], x: { d: [0, QS.length - 1], t: QS.flatMap((q, i) => q.endsWith('Q1') ? [i] : []), f: i => QS[i], tick: i => QS[i].slice(0, 4), name: 'Quarter', title: 'Calendar quarter of approval' },
  y: { d: [0, 1], t: ticks(0, 1, .25), f: v => (v * 100).toFixed(0) + '%', name: 'At most $35,000', title: 'Share of approvals of $35,000 or less' },
  series: qSeries,
}), { head: ['Quarter', 'Guarantee', 'Loans', 'At most $35,000'], rows: GQ.map(r => [r.quarter, pct(r.sba_share), r.loans.toLocaleString(), pct(r.share_at_most_35k)]) },
GQ_LEVELS.map(([, c, n]) => ['line', c, n]));

const SD = DATA.shap_dependence.filter(r => r.feature === 'sba_share' && r.model === 'xgboost' && r.loans >= 300);
const SD_G = [['train', 'Train, FY2001-04'], ['test FY06-08', 'Test, FY2006-08'], ['test FY09-10', 'Test, FY2009-10']];
const SD_V = [1, .9, .85, .8, .75, .5];
fig('f-shap', host => panels(host, {
  labelW: 130, x: { d: [-9, 2], t: [-8, -6, -4, -2, 0, 2], f: v => (v < 0 ? '−' : '') + Math.abs(v) }, ref: 0,
  panels: SD_G.map(([g, title]) => ({ title, rows: SD_V.flatMap(v => { const r = SD.find(q => q.group === g && Math.abs(q.x_mean - v) < .006); return r ? [{ label: `${(v * 100).toFixed(0)}% guaranteed`, pts: [
    { x: r.mean_shap, color: V('s1'), tip: { h: `${(v * 100).toFixed(0)}% guaranteed, ${title}`, rows: [[V('s1'), 'XGBoost learned', sgn(r.mean_shap)], [V('s2'), 'Observed shift', sgn(r.observed_logit_shift)], [null, 'Loans', r.loans.toLocaleString()], [null, 'Default rate', pct(r.default_rate)]] } },
    { x: r.observed_logit_shift, color: V('s2'), tip: { h: `${(v * 100).toFixed(0)}% guaranteed, ${title}`, rows: [[V('s1'), 'XGBoost learned', sgn(r.mean_shap)], [V('s2'), 'Observed shift', sgn(r.observed_logit_shift)], [null, 'Loans', r.loans.toLocaleString()], [null, 'Default rate', pct(r.default_rate)]] } }] }] : []; }) })),
}), { head: ['Period', 'sba_share', 'Loans', 'Default rate', 'Learned (mean SHAP)', 'Observed logit shift'], rows: SD.map(r => [r.group, r.x_mean, r.loans.toLocaleString(), pct(r.default_rate), sgn(r.mean_shap), sgn(r.observed_logit_shift)]) },
[['dot', V('s1'), 'What XGBoost learned (mean SHAP, log-odds)'], ['dot', V('s2'), 'What the data show (observed log-odds shift)']]);

const PSI = DATA.feature_shift, FEATS = [...new Set(PSI.map(r => r.feature))];
const psiMax = f => Math.max(...PSI.filter(r => r.feature === f).map(r => r.psi));
const psiRows = [...FEATS].sort((a, b) => psiMax(b) - psiMax(a));
fig('f-psi', host => heat(host, {
  rows: psiRows, cols: FYS.map(y => '\u2019' + String(y).slice(2)), cw: Math.floor((width(host) - 130) / 10), m: [24, 4, 4, 130], d: [0, 1.8], labelMin: .25, hl: 'sba_share', name: 'PSI', f: f2,
  val: (f, y) => { const r = PSI.find(q => q.feature === f && q.fy === 2000 + +y.slice(1)); return r ? r.psi : null; },
}), { head: ['Feature', 'FY', 'PSI', 'Share missing', 'Share unseen'], rows: PSI.map(r => [r.feature, r.fy, f3(r.psi), pct(r.share_missing), pct(r.share_unseen)]) });

const IMP = DATA.shap_importance.filter(r => r.model === 'xgboost'), PERIODS = ['train', 'FY2005', 'FY2006', 'FY2007', 'FY2008', 'FY2009', 'FY2010'];
const impAt = (f, p) => IMP.find(r => r.feature === f && r.period === p);
const impRows = [...FEATS].sort((a, b) => impAt(b, 'FY2010').mean_abs_shap - impAt(a, 'FY2010').mean_abs_shap);
fig('f-imp', host => heat(host, {
  rows: impRows, cols: PERIODS.map(p => p === 'train' ? 'train' : '\u2019' + p.slice(4)), cw: Math.floor((width(host) - 130) / 7), m: [24, 4, 4, 130], d: [0, .7], labelMin: .3, hl: 'sba_share', name: 'Mean |SHAP|', f: f2,
  val: (f, p) => { const r = impAt(f, p === 'train' ? p : 'FY20' + p.slice(1)); return r ? r.mean_abs_shap : null; },
}), { head: ['Feature', 'Period', 'Mean |SHAP|', 'Mean SHAP'], rows: IMP.map(r => [r.feature, r.period, f3(r.mean_abs_shap), sgn(r.mean_shap)]) });

const AB = DATA.shap_ablation_auc, abFeats = [...new Set(AB.filter(r => r.model === 'xgboost').map(r => r.removed))].filter(f => !['nothing', 'all interactions', 'sba_share'].includes(f));
const abSeries = (model, f) => AB.filter(r => r.model === model && r.removed === f).map(r => [r.fy, r.auc_change]);
fig('f-ablate', host => line(host, {
  h: 340, m: [26, 90, 46, 50], ref: 0, bands: SPLIT_BANDS.slice(1), tipN: 4, x: FYAXIS, y: { d: [-.07, .16], t: [-.05, 0, .05, .1, .15], f: sgn, name: 'AUC change', title: 'AUC change when the feature’s SHAP is removed' },
  series: [...abFeats.map(f => ({ name: f, color: V('muted'), w: 1.25, end: false, pts: abSeries('xgboost', f) })),
    { name: 'sba_share, XGBoost', color: V('s1'), w: 2.5, label: sgn(abSeries('xgboost', 'sba_share').at(-1)[1]), pts: abSeries('xgboost', 'sba_share') },
    { name: 'sba_share, logistic', color: V('s2'), w: 2.5, label: sgn(abSeries('logistic', 'sba_share').at(-1)[1]), pts: abSeries('logistic', 'sba_share') }],
}), { head: ['Model', 'Removed feature', 'FY', 'AUC', 'AUC change'], rows: AB.map(r => [r.model, r.removed, r.fy, f3(r.auc), sgn(r.auc_change)]) },
[['line', V('s1'), 'XGBoost, sba_share removed'], ['line', V('s2'), 'Logistic, sba_share removed'], ['line', V('muted'), 'XGBoost, any other feature removed']]);

const SF = DATA.single_feature_auc, sfFeats = [...new Set(SF.map(r => r.feature))];
const sfSeries = f => SF.filter(r => r.feature === f).map(r => [r.fy, r.auc_train_bins]);
fig('f-single', host => line(host, {
  h: 340, m: [26, 90, 46, 50], ref: .5, bands: SPLIT_BANDS, tipN: 4, x: FYAXIS, y: { d: [.42, .7], t: [.45, .5, .55, .6, .65], f: f2, name: 'AUC', title: 'Single-feature AUC, scored with train default rates' },
  series: [...sfFeats.filter(f => f !== 'sba_share').map(f => ({ name: f, color: V('muted'), w: 1.25, end: false, pts: sfSeries(f) })),
    { name: 'sba_share', color: V('s1'), w: 2.5, label: f2(sfSeries('sba_share').at(-1)[1]), pts: sfSeries('sba_share') }],
}), { head: ['Feature', 'FY', 'AUC (train bins)'], rows: SF.map(r => [r.feature, r.fy, f3(r.auc_train_bins)]) },
[['line', V('s1'), 'sba_share'], ['line', V('muted'), 'Each other feature']]);

const AB_SEGS = [['all', 'All test'], ['FY2009', 'FY2009'], ['FY2010', 'FY2010']];
const abAt = (run, seg) => (seg === 'all' ? testAll : metric('test', seg)).find(r => r.run === run);
const abOrder = [...testAll].sort((a, b) => abAt(b.run, 'FY2010').roc_auc - abAt(a.run, 'FY2010').roc_auc);
fig('f-ablation', host => panels(host, {
  labelW: 250, x: { d: [.5, .76], t: [.5, .6, .7], f: f2 },
  panels: AB_SEGS.map(([seg, title]) => ({ title, rows: abOrder.map(t => { const r = abAt(t.run, seg); return { label: runName(r), strong: t.run === 'c_xgboost', pts: [{ x: r.roc_auc, color: famColor(r), hollow: r.eval === 'sample', tip: { h: `${runName(r)}, ${title}`, rows: [[famColor(r), 'AUC', f3(r.roc_auc)], [null, 'Loans', r.n_loans.toLocaleString()]] } }] }; }) })),
}), { head: ['Run', 'All test', 'FY2009', 'FY2010'], rows: abOrder.map(t => [runName(t), ...AB_SEGS.map(([s]) => f3(abAt(t.run, s).roc_auc))]) },
[...famLegend, ['ring', V('ink2'), 'Open ring: 5,000-loan sample']]);

const rl = DATA.classic_runs.find(r => r.name === 'c_xgboost_relabel'), rp = JSON.parse(rl.params);
document.getElementById('relabel').textContent =
  `Relabeling train charge-offs after 1 October 2005 as non-defaults leaves ${(rp.train_defaults - rp.labels_flipped).toLocaleString()} of ${rp.train_defaults.toLocaleString()} train defaults. The model then predicts ${pct(testAll.find(r => r.run === 'c_xgboost_relabel').mean_pred)} default on a test set that is ${pct(testAll[0].default_rate)} defaults, and its test AUC falls to ${f3(rl.test_auc)}.`;

const VC = DATA.vintage_coverage, CM = DATA.chargeoff_months;
const vint = FYS.map((fy, i) => ({
  name: `FY${fy}`, color: `color-mix(in oklab, var(--seq-hi) ${50 + 50 * i / 9}%, var(--seq-lo))`, w: 2, label: [2001, 2004, 2007, 2010].includes(fy) ? `FY${fy}` : null,
  pts: [[0, 0], ...CM.filter(r => r.ApprovalFY === fy).map(r => [r.months_bin + 12, r.cum_share * VC.find(v => v.fy === fy).default_rate])],
}));
fig('f-cens', host => line(host, {
  h: 340, m: [26, 60, 44, 50], tipN: 10, x: { d: [0, 168], t: ticks(0, 156, 24), f: v => v + ' mo', name: 'Months since approval', title: 'Months since approval, 12-month bins' }, y: { d: [0, .45], t: ticks(0, .4, .1), f: v => (v * 100).toFixed(0) + '%', name: 'Charged off', title: 'Share of loans charged off' },
  series: vint,
}), { head: ['Vintage', 'Months since approval', 'Cumulative share of loans charged off'], rows: vint.flatMap(s => s.pts.slice(1).map(p => [s.name, p[0], pct(p[1])])) },
null);

const VCs = VC.filter(r => r.fy <= 2013);
fig('f-window', host => dots(host, {
  w: width(host), m: [20, 24, 46, 90], x: { d: [0, 170], t: ticks(0, 168, 24), f: v => v, title: 'Months since approval' },
  rows: VCs.map(r => ({
    label: `FY${r.fy}`, strong: r.fy >= 2009,
    pts: [{ x: r.median_months_to_chgoff, color: V('muted'), tip: { h: `FY${r.fy}`, rows: [[V('muted'), 'Median months to charge-off', r.median_months_to_chgoff.toFixed(0)], [V('ink2'), '90th percentile', r.p90_months_to_chgoff.toFixed(0)], [V('ink'), 'Months observed', r.months_observed.toFixed(0)]] } },
      { x: r.p90_months_to_chgoff, color: V('ink2'), tip: { h: `FY${r.fy}`, rows: [[V('muted'), 'Median months to charge-off', r.median_months_to_chgoff.toFixed(0)], [V('ink2'), '90th percentile', r.p90_months_to_chgoff.toFixed(0)], [V('ink'), 'Months observed', r.months_observed.toFixed(0)]] } },
      { x: r.months_observed, color: V('ink'), r: 4, tip: { h: `FY${r.fy}`, rows: [[V('muted'), 'Median months to charge-off', r.median_months_to_chgoff.toFixed(0)], [V('ink2'), '90th percentile', r.p90_months_to_chgoff.toFixed(0)], [V('ink'), 'Months observed', r.months_observed.toFixed(0)]] } }],
  })),
}), { head: ['Vintage', 'Loans', 'Default rate', 'Median months', 'P90 months', 'Months observed', 'Defaults seen by end of FY2009', 'Defaults seen by end of FY2010'], rows: VC.map(r => [`FY${r.fy}`, r.loans.toLocaleString(), pct(r.default_rate), r.median_months_to_chgoff.toFixed(0), r.p90_months_to_chgoff.toFixed(0), r.months_observed.toFixed(0), pct(r.share_defaults_within_fy2009_window), pct(r.share_defaults_within_fy2010_window)]) },
[['dot', V('muted'), 'Median months to charge-off'], ['dot', V('ink2'), '90th percentile'], ['dot', V('ink'), 'Months observed (to 2014-08-29)']]);

const cols = [['Run', r => runName(r)], ['Eval', r => r.eval], ['Loans', r => r.loans.toLocaleString()], ['Default rate', r => r.default_rate, pct], ['Mean pred.', r => r.mean_pred, pct], ['ROC AUC', r => r.roc_auc, f3], ['PR AUC', r => r.pr_auc, f3], ['Brier', r => r.brier, f3], ['ECE', r => r.ece, f3]];
const selSplit = document.getElementById('sel-split'), selSeg = document.getElementById('sel-seg');
let sortBy = 5, sortDir = -1;
function renderTable() {
  const rows = M.filter(r => r.split === selSplit.value && r.segment === selSeg.value);
  rows.sort((a, b) => { const x = cols[sortBy][1](a), y = cols[sortBy][1](b); return sortDir * (x < y ? -1 : x > y ? 1 : 0); });
  const t = tableOf(document.getElementById('metrics-table'), cols.map((c, i) => c[0] + (i === sortBy ? (sortDir < 0 ? ' ↓' : ' ↑') : '')), rows.map(r => cols.map(c => c[2] ? c[2](c[1](r)) : c[1](r))), true);
  t.querySelectorAll('th').forEach(th => { const go = () => { const k = +th.dataset.k; sortDir = k === sortBy ? -sortDir : -1; sortBy = k; renderTable(); }; th.onclick = go; th.onkeydown = e => e.key === 'Enter' && go(); });
}
const segs = [...new Set(M.map(r => r.segment))];
for (const s of ['val', 'test']) selSplit.add(new Option(s === 'val' ? 'Validation (FY2005)' : 'Test (FY2006-10)', s));
for (const s of segs) selSeg.add(new Option(s.replace('_', ' '), s));
selSplit.value = 'test';
selSplit.onchange = selSeg.onchange = renderTable;

const root = document.documentElement, themeBtn = document.getElementById('theme');
const setTheme = t => { root.dataset.theme = t; themeBtn.textContent = t === 'dark' ? 'Light mode' : 'Dark mode'; draws.forEach(d => d()); };
themeBtn.onclick = () => setTheme(dark() ? 'light' : 'dark');
setTheme(location.hash === '#dark' || (!location.hash && matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light');
renderTable();
let timer;
addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(() => draws.forEach(d => d()), 150); });
