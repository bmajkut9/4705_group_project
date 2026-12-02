// The loan scorer at the top of the page: form -> Scorer -> verdict card, SHAP waterfall,
// what-if curve and cutoff curve. Runs after app.js and reuses its chart helpers.
const META = SCORER.meta, MODELS = SCORER.models;
const SECTORS = {
  11: 'Agriculture, forestry, fishing', 21: 'Mining, oil and gas', 22: 'Utilities', 23: 'Construction',
  '31-33': 'Manufacturing', 42: 'Wholesale trade', '44-45': 'Retail trade', '48-49': 'Transportation and warehousing',
  51: 'Information', 52: 'Finance and insurance', 53: 'Real estate and rental', 54: 'Professional and technical services',
  55: 'Management of companies', 56: 'Administrative and waste services', 61: 'Educational services',
  62: 'Health care and social assistance', 71: 'Arts, entertainment, recreation', 72: 'Accommodation and food services',
  81: 'Other services', 92: 'Public administration',
};
const SIMILAR_BAND = 0.025;  // "loans ranked like this": within 2.5% of all test loans on either side
const WATERFALL_ROWS = 9;
const PROB_TICKS = [.001, .002, .005, .01, .02, .03, .05, .07, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, .95];
const money = v => '$' + Math.round(v).toLocaleString();
const yesNoText = v => (v === null ? 'not recorded' : v ? 'yes' : 'no');
const blank = v => v === null || Number.isNaN(v);

// What each feature is called on the page and how its value reads, from the raw inputs.
const FEATURE = {
  log_loan_amount: ['Loan amount', (f, r) => money(r.GrAppv)],
  loan_size_bucket: ['Loan size band', f => f.loan_size_bucket ?? 'not recorded'],
  sba_share: ['Guaranteed share', f => pct(f.sba_share)],
  log_employees: ['Employees', (f, r) => (blank(f.log_employees) ? 'not recorded' : String(r.NoEmp))],
  log_jobs_created: ['Jobs created', (f, r) => (blank(f.log_jobs_created) ? 'not recorded' : String(r.CreateJob))],
  log_jobs_retained: ['Jobs retained', (f, r) => (blank(f.log_jobs_retained) ? 'not recorded' : String(r.RetainedJob))],
  log_bank_loans: ["Lender's FY2001-04 loans", f => Math.round(Math.expm1(f.log_bank_loans)).toLocaleString()],
  bank_default_rate: ["Lender's FY2001-04 default rate", f => (f.bank_default_rate === null ? 'no history' : pct(f.bank_default_rate))],
  is_new_business: ['New business', f => yesNoText(f.is_new_business)],
  is_urban: ['Urban', f => yesNoText(f.is_urban)],
  is_franchise: ['Franchise', f => yesNoText(f.is_franchise)],
  is_revolving_line: ['Revolving line', f => yesNoText(f.is_revolving_line)],
  is_low_doc: ['LowDoc', f => yesNoText(f.is_low_doc)],
  same_state_bank: ['Lender in same state', f => yesNoText(f.same_state_bank)],
  naics_sector: ['Industry', f => (f.naics_sector ? SECTORS[f.naics_sector] : 'not recorded')],
  State: ['State', f => f.State ?? 'not recorded'],
};

// What-if sweeps: feature-level values, an x position for each, and how to label it.
const log10 = Math.log10;
const counts = [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200];
const sizeBucket = amount => META.size_labels.find((_, i) => amount <= (META.size_bins[i + 1] ?? Infinity));
const WHATIF = {
  amount: {
    label: 'Loan amount',
    values: Array.from({ length: 61 }, (_, i) => 10 ** (3.7 + i * 2.6 / 60)),
    apply: (f, v) => ({ ...f, log_loan_amount: Math.log(v), loan_size_bucket: sizeBucket(v) }),
    current: (f, r) => r.GrAppv, x: log10, fmt: money,
    ticks: [1e4, 3e4, 1e5, 3e5, 1e6, 3e6], tick: v => (v >= 1e6 ? `$${v / 1e6}M` : `$${v / 1e3}k`),
  },
  share: {
    label: 'Guaranteed share',
    values: Array.from({ length: 51 }, (_, i) => .5 + i * .01),
    apply: (f, v) => ({ ...f, sba_share: v }),
    current: f => f.sba_share, x: v => v, fmt: v => pct(v), ticks: [.5, .6, .7, .8, .9, 1], tick: v => (v * 100).toFixed(0) + '%',
  },
  bank: {
    label: "Lender's FY2001-04 default rate",
    values: Array.from({ length: 51 }, (_, i) => i * .01),
    apply: (f, v) => ({ ...f, bank_default_rate: v }),
    current: f => f.bank_default_rate, x: v => v, fmt: v => pct(v), ticks: [0, .1, .2, .3, .4, .5], tick: v => (v * 100).toFixed(0) + '%',
  },
  ...Object.fromEntries([['employees', 'Employees', 'log_employees', 'NoEmp'], ['created', 'Jobs created', 'log_jobs_created', 'CreateJob'],
    ['retained', 'Jobs retained', 'log_jobs_retained', 'RetainedJob']].map(([key, label, feature, field]) => [key, {
    label, values: counts, apply: (f, v) => ({ ...f, [feature]: Math.log1p(v) }),
    current: (f, r) => r[field], x: Math.log1p, fmt: String, ticks: [0, 2, 5, 12, 30, 80, 200], tick: String,
  }])),
};

const $ = id => document.getElementById(id);
const form = $('loan');
const fieldIds = ['GrAppv', 'SBA_Appv', 'RevLineCr', 'LowDoc', 'State', 'NAICS', 'NoEmp', 'CreateJob', 'RetainedJob',
  'NewExist', 'UrbanRural', 'FranchiseCode', 'Bank', 'BankState'];
const option = (value, text) => new Option(text, value);
// Lenders can sit where no FY2001-04 borrower did (PR, GU, VI), so their list is wider.
const lenderStates = [...new Set([...META.categories.State, ...Object.values(META.banks).map(b => b[2]).filter(Boolean)])].sort();
for (const [id, list] of [['State', META.categories.State], ['BankState', lenderStates]]) {
  for (const s of list) $(id).add(option(s, s));
  $(id).add(option('', 'Not recorded'));
}
for (const code of META.valid_sectors) $('NAICS').add(option(code, `${code} ${SECTORS[code]}`));
$('NAICS').add(option('', 'Not recorded'));
$('banks').append(...Object.keys(META.banks).map(name => new Option(name)));
for (const [key, w] of Object.entries(WHATIF)) $('whatif-feature').add(option(key, w.label));

const numberOrNull = id => ($(id).value === '' ? null : +$(id).value);
function readForm() {
  const sector = $('NAICS').value;
  return {
    GrAppv: numberOrNull('GrAppv'), SBA_Appv: numberOrNull('SBA_Appv'),
    NoEmp: numberOrNull('NoEmp'), CreateJob: numberOrNull('CreateJob'), RetainedJob: numberOrNull('RetainedJob'),
    NewExist: numberOrNull('NewExist'), UrbanRural: numberOrNull('UrbanRural'),
    FranchiseCode: $('FranchiseCode').checked ? 2 : 0,
    RevLineCr: $('RevLineCr').value || null, LowDoc: $('LowDoc').value || null,
    State: $('State').value || null, BankState: $('BankState').value || null,
    NAICS: sector ? sector.slice(0, 2) : null, Bank: $('Bank').value.trim(),
  };
}

function sectorOf(naics) {
  if (!naics) return '';
  const two = String(naics).slice(0, 2);
  const grouped = META.sector_groups[two] || two;
  return META.valid_sectors.includes(grouped) ? grouped : '';
}

let example = null;  // the test loan the form was loaded from, until an input is edited
function fillForm(raw) {
  $('GrAppv').value = raw.GrAppv; $('SBA_Appv').value = raw.SBA_Appv;
  for (const id of ['NoEmp', 'CreateJob', 'RetainedJob']) $(id).value = raw[id] ?? '';
  $('NewExist').value = [1, 2].includes(raw.NewExist) ? raw.NewExist : '';
  $('UrbanRural').value = [1, 2].includes(raw.UrbanRural) ? raw.UrbanRural : '';
  $('FranchiseCode').checked = raw.FranchiseCode > 1;
  $('RevLineCr').value = ['Y', 'N'].includes(raw.RevLineCr) ? raw.RevLineCr : '';
  $('LowDoc').value = ['Y', 'N'].includes(raw.LowDoc) ? raw.LowDoc : '';
  $('State').value = raw.State ?? ''; $('BankState').value = raw.BankState ?? '';
  $('NAICS').value = sectorOf(raw.NAICS);
  $('Bank').value = raw.Bank ?? '';
}

const EX = SCORER.examples;
const exLabel = r => `${r.default ? 'Defaulted' : 'Repaid'} · ${money(r.GrAppv)} · ${SECTORS[sectorOf(r.NAICS)] ?? 'industry not recorded'} · ${r.State}`;
$('ex').add(option('', 'Choose a loan'));
for (const fy of [...new Set(EX.map(r => r.ApprovalFY))]) {
  const group = document.createElement('optgroup');
  group.label = `FY${fy}`;
  EX.forEach((r, i) => { if (r.ApprovalFY === fy) group.append(option(i, exLabel(r))); });
  $('ex').append(group);
}
function loadExample(i) {
  example = EX[i];
  $('ex').value = i;
  fillForm(example);
  update();
}
$('ex').onchange = () => $('ex').value !== '' && loadExample(+$('ex').value);
$('ex-random').onclick = () => loadExample(Math.floor(Math.random() * EX.length));

form.addEventListener('input', e => {
  if (e.target.id === 'ex') return;
  if (e.target.id === 'Bank') {
    const bank = META.banks[$('Bank').value.trim()];
    if (bank) $('BankState').value = bank[2];
  }
  example = null;
  $('ex').value = '';
  update();
});
form.addEventListener('submit', e => e.preventDefault());
document.querySelectorAll('input[name=model]').forEach(r => { r.onchange = update; });
$('decline').oninput = update;
$('whatif-feature').onchange = drawCharts;

const modelName = () => document.querySelector('input[name=model]:checked').value;
const MODEL_LABEL = { c_xgboost_no_sba_share: 'XGBoost without the guaranteed share', c_xgboost: 'Original XGBoost' };
const otherModel = name => (name === 'c_xgboost' ? 'c_xgboost_no_sba_share' : 'c_xgboost');
const sbaLate = share => DATA.sba_share_population.find(r => r.period === 'FY2009-10' && Math.abs(r.sba_share - share) < 1e-9);
const sbaEarly = share => DATA.sba_share_population.find(r => r.period === 'FY2001-08' && Math.abs(r.sba_share - share) < 1e-9);

let state = null;  // the scored loan, shared by the card and the charts
function update() {
  const raw = readForm();
  if (!(raw.GrAppv > 0) || raw.SBA_Appv === null) {
    $('verdict').textContent = 'Enter the amount approved and the guaranteed amount.';
    $('stats').textContent = '';
    state = null;
    return drawCharts();
  }
  const feats = Scorer.features(raw, META);
  const name = modelName(), model = MODELS[name], table = model.test_scores;
  const ex = Scorer.explain(model, Scorer.encode(feats, model, META));
  const share = +$('decline').value;
  const policy = Scorer.policy(table, share);
  state = { raw, feats, name, model, table, ex, share, policy, decline: share > 0 && ex.p >= policy.cutoff };
  renderCard();
  drawCharts();
}

function stat(term, value, note) {
  const dt = document.createElement('dt'), dd = document.createElement('dd');
  dt.textContent = term; dd.textContent = value;
  if (note) { const s = document.createElement('small'); s.textContent = note; dd.append(s); }
  $('stats').append(dt, dd);
}

function renderCard() {
  const { raw, feats, name, table, ex, share, policy, decline } = state;
  const rank = Scorer.percentile(table, ex.p);
  const verdict = $('verdict');
  verdict.textContent = '';
  verdict.className = decline ? 'decline' : 'approve';
  const mark = document.createElement('span'); mark.className = 'mark-icon'; mark.textContent = decline ? '✕' : '✓'; mark.setAttribute('aria-hidden', 'true');
  const word = document.createElement('strong'); word.textContent = decline ? 'Decline' : 'Approve';
  const why = document.createElement('span');
  why.textContent = share === 0 ? 'No cutoff set.' : `${decline ? 'Inside' : 'Outside'} the riskiest ${pct(share).replace('.0', '')} of FY2006-10 loans.`;
  verdict.append(mark, word, why);

  $('stats').textContent = '';
  stat('Risk rank', `Riskier than ${pct(rank)} of loans`, 'Among the FY2006-10 test loans, by this model.');
  stat('Loans ranked like this', `${pct(Scorer.similarRate(table, ex.p, SIMILAR_BAND))} defaulted`, `Test loans within ${pct(SIMILAR_BAND)} of this rank on either side.`);
  const mean = DATA.metrics.find(r => r.run === name && r.split === 'test' && r.segment === 'all').mean_pred;
  stat('Model output', pct(ex.p), `On the FY2001-04 scale, which runs low: it averages ${pct(mean)} on test loans, of which ${pct(table.default_rate)} defaulted.`);
  if (example) stat('Actual outcome', example.default ? 'Charged off' : 'Paid in full', `FY${example.ApprovalFY} test loan.`);

  $('decline-out').textContent = pct(share).replace('.0', '');
  $('policy-note').textContent = share === 0 ? 'Approving every test loan, the default rate is ' + pct(table.default_rate) + '.'
    : `On the test loans this cutoff (output ${pct(policy.cutoff)}) catches ${pct(policy.caught)} of defaults. Approved loans default at ${pct(policy.approvedRate)} and declined loans at ${pct(policy.declinedRate)}.`;

  $('share-note').textContent = raw.SBA_Appv > raw.GrAppv ? 'More than the amount approved: scored as 100% guaranteed.' : `${pct(feats.sba_share)} guaranteed`;
  const bank = META.banks[raw.Bank];
  $('bank-note').textContent = raw.Bank === '' ? 'Blank: no lender history.'
    : bank ? `${bank[0].toLocaleString()} FY2001-04 loans, ${pct(bank[1])} default rate (shrunk toward the average).`
      : 'Not a FY2001-04 lender: the model gets no history for it.';

  const other = otherModel(name), om = MODELS[other];
  const op = Scorer.score(om, Scorer.encode(feats, om, META));
  const notes = [`${MODEL_LABEL[other]} gives output ${pct(op)}, riskier than ${pct(Scorer.percentile(om.test_scores, op))} of loans.`];
  const late = sbaLate(feats.sba_share), early = sbaEarly(feats.sba_share);
  if (name === 'c_xgboost' && late && early && feats.sba_share >= .9) {
    notes.push(`Loans with a ${pct(feats.sba_share).replace('.0', '')} guarantee defaulted at ${pct(early.default_rate)} through FY2008, and this model learned that from FY2001-04. In FY2009-10 they defaulted at ${pct(late.default_rate)}.`);
  }
  $('other-model').textContent = notes.join(' ');
}

const logit = p => Math.log(p / (1 - p));
const sigmoid = m => 1 / (1 + Math.exp(-m));

function waterfall(host) {
  host.textContent = '';
  if (!state) return;
  const { feats, raw, model, ex } = state;
  const items = model.features.map((f, i) => ({ f, phi: ex.phi[i] })).sort((a, b) => Math.abs(b.phi) - Math.abs(a.phi));
  const shown = items.slice(0, WATERFALL_ROWS), rest = items.slice(WATERFALL_ROWS);
  const rows = shown.map(({ f, phi }) => ({ label: FEATURE[f][0], value: FEATURE[f][1](feats, raw), phi }));
  if (rest.length) rows.push({ label: `${rest.length} other inputs`, value: '', phi: rest.reduce((s, r) => s + r.phi, 0) });
  let at = ex.base;
  for (const r of rows) { r.from = at; at += r.phi; r.to = at; }
  const ends = [ex.base, ...rows.map(r => r.to)];
  const mid = (Math.min(...ends) + Math.max(...ends)) / 2, half = Math.max(.8, (Math.max(...ends) - Math.min(...ends)) / 2 + .25);
  const lo = mid - half, hi = mid + half;
  const w = width(host), narrow = w < 600;  // narrow screens put each row's name above its bar
  const rh = narrow ? 40 : 26, mt = 10, mb = 40, ml = narrow ? 12 : 290, mr = narrow ? 56 : 70, h = mt + (rows.length + 2) * rh + mb;
  const inside = PROB_TICKS.filter(p => logit(p) > lo && logit(p) < hi);
  const probTicks = inside.filter((_, i) => inside.length <= 7 || i % 2 === 0);
  const F = frame(host, { w, h, m: [mt, mr, mb, ml], gx: true,
    x: { d: [lo, hi], t: probTicks.map(logit), f: m => pct(sigmoid(m)).replace('.0', ''), title: narrow ? 'Model output' : 'Model output (log-odds scale, labeled as probability)' } });
  const { s, X } = F;
  const row = (i, label, strong) => {
    const y = mt + i * rh + rh / 2 + (narrow ? 6 : 0);
    if (narrow) txt(s, ml, y - 12, label, { class: strong ? 'strong' : '' });
    else txt(s, ml - 12, y + 4, label, { 'text-anchor': 'end', class: strong ? 'strong' : '' });
    return y;
  };
  const endDot = (i, m, label, tip) => {
    const y = row(i, label, true);
    el('line', { x1: X(m), x2: X(m), y1: y - rh / 2 + 2, y2: y + rh / 2 - 2, stroke: V('ink'), 'stroke-width': 2 }, s);
    txt(s, X(m) + 8, y + 4, pct(sigmoid(m)), { class: 'num strong' });
    hitDot(s, X(m), y, tip);
  };
  endDot(0, ex.base, 'Average FY2001-04 loan', { h: 'Average training loan', rows: [[null, 'Log-odds', ex.base.toFixed(3)], [null, 'Output', pct(sigmoid(ex.base))]] });
  rows.forEach((r, i) => {
    const y = row(i + 1, r.value ? `${r.label}: ${r.value}` : r.label, false);
    const x0 = X(Math.min(r.from, r.to)), x1 = X(Math.max(r.from, r.to)), c = r.phi > 0 ? V('div-pos') : V('div-neg');
    const bar = el('rect', { x: x0, y: y - 8, width: Math.max(2, x1 - x0), height: 16, rx: 2, fill: c, tabindex: 0, class: 'mark' }, s);
    el('line', { x1: X(r.to), x2: X(r.to), y1: y + 8, y2: y + rh - 8, stroke: V('axis') }, s);
    const right = r.phi > 0 || x0 - 52 < ml;  // a label left of the bar would run into the row name
    txt(s, right ? x1 + 6 : x0 - 6, y + 4, sgn(r.phi), { 'text-anchor': right ? 'start' : 'end', class: 'num' });
    bindTip(bar, () => ({ h: r.label + (r.value ? ` = ${r.value}` : ''), rows: [[c, r.phi > 0 ? 'Raises risk by' : 'Lowers risk by', Math.abs(r.phi).toFixed(3) + ' log-odds'], [null, 'Output after this input', pct(sigmoid(r.to))]] }));
  });
  endDot(rows.length + 1, ex.margin, 'This loan', { h: 'This loan', rows: [[null, 'Log-odds', ex.margin.toFixed(3)], [null, 'Output', pct(ex.p)]] });
  return { rows, base: ex.base, margin: ex.margin };
}

function whatIf(host) {
  host.textContent = '';
  if (!state) return;
  const w = WHATIF[$('whatif-feature').value], { feats, raw, model, policy, share, ex } = state;
  const pts = w.values.map(v => [w.x(v), Scorer.score(model, Scorer.encode(w.apply(feats, v), model, META)), v]);
  const cur = w.current(feats, raw);
  const ys = pts.map(p => p[1]).concat(ex.p, share > 0 ? policy.cutoff : ex.p);
  const top = Math.min(1, Math.ceil(Math.max(...ys) * 10 + .5) / 10);
  const series = [{ name: 'Model output', color: V('s1'), end: false, pts: pts.map(p => [p[0], p[1]]) }];
  if (cur !== null && cur !== undefined && !Number.isNaN(cur)) series.push({ name: 'This loan', color: V('ink'), dots: true, pts: [[w.x(cur), ex.p]] });
  const xs = pts.map(p => p[0]);
  const F = line(host, {
    h: 300, m: [26, 70, 46, 50], ref: share > 0 ? policy.cutoff : undefined,
    x: { d: [Math.min(...xs), Math.max(...xs)], t: w.ticks.map(w.x), f: x => w.fmt(pts.reduce((b, p) => (Math.abs(p[0] - x) < Math.abs(b[0] - x) ? p : b))[2]), tick: x => w.tick(w.ticks.find(t => Math.abs(w.x(t) - x) < 1e-9)), name: w.label, title: w.label },
    y: { d: [0, top], t: ticks(0, top, top > .5 ? .2 : .1), f: v => pct(v).replace('.0', ''), name: 'Output', title: 'Model output' },
    series,
  });
  if (share > 0) txt(F.s, F.w - F.mr + 6, F.Y(policy.cutoff) + 4, 'cutoff');
  return pts;
}

function gains(host) {
  host.textContent = '';
  if (!state) return;
  const { table, ex, share, policy } = state;
  const step = Math.ceil(table.score.length / 120);
  const pts = [];
  for (let i = table.score.length - 1; i >= 0; i -= step) pts.push([1 - table.loans_below[i], 1 - table.defaults_below[i]]);
  pts.push([1, 1]);
  pts.unshift([0, 0]);
  const F = line(host, {
    h: 300, m: [26, 24, 46, 50], diag: true,
    x: { d: [0, 1], t: ticks(0, 1, .2), f: v => pct(v).replace('.0', ''), name: 'Loans declined', title: 'Share of test loans declined, riskiest first' },
    y: { d: [0, 1], t: ticks(0, 1, .2), f: v => pct(v).replace('.0', ''), name: 'Defaults caught', title: 'Share of test defaults caught' },
    series: [{ name: 'This model', color: V('s1'), end: false, pts }],
  });
  const { s, X, Y } = F;
  if (share > 0) {
    el('line', { x1: X(share), x2: X(share), y1: F.mt, y2: F.h - F.mb, stroke: V('ink2'), 'stroke-dasharray': '3 3' }, s);
    txt(s, X(share) + 6, F.mt + 12, `cutoff: ${pct(policy.caught).replace('.0', '')} caught`);
  }
  const rank = Scorer.percentile(table, ex.p), declined = 1 - rank;
  const caught = pts.reduce((b, p) => (Math.abs(p[0] - declined) < Math.abs(b[0] - declined) ? p : b))[1];
  el('circle', { cx: X(declined), cy: Y(caught), r: 5, fill: V('ink'), stroke: V('surface'), 'stroke-width': 2 }, s);
  hitDot(s, X(declined), Y(caught), { h: 'This loan', rows: [[V('ink'), 'Riskier than', pct(rank)], [null, 'A cutoff here would catch', pct(caught) + ' of defaults']] });
  return pts;
}

// Each scorer chart gets a Table button whose table is rebuilt with the chart.
const LIVE = [
  ['f-why', waterfall, out => ({ head: ['Input', 'Value', 'SHAP (log-odds)', 'Output after'], rows: out ? [['Average FY2001-04 loan', '', '', pct(sigmoid(out.base))], ...out.rows.map(r => [r.label, r.value, sgn(r.phi), pct(sigmoid(r.to))])] : [] })],
  ['f-whatif', whatIf, out => ({ head: [WHATIF[$('whatif-feature').value].label, 'Model output'], rows: (out || []).map(p => [WHATIF[$('whatif-feature').value].fmt(p[2]), pct(p[1])]) })],
  ['f-gains', gains, out => ({ head: ['Loans declined', 'Defaults caught'], rows: (out || []).map(p => [pct(p[0]), pct(p[1])]) })],
];
const liveViews = LIVE.map(([id]) => {
  const f = $(id), host = f.querySelector('.chart');
  const view = document.createElement('div'); view.className = 'tablev'; view.hidden = true;
  const b = document.createElement('button'); b.type = 'button'; b.textContent = 'Table';
  b.onclick = () => { view.hidden = !view.hidden; host.hidden = !view.hidden; b.textContent = view.hidden ? 'Table' : 'Chart'; };
  const tools = document.createElement('div'); tools.className = 'tools'; tools.append(b);
  f.prepend(tools); host.after(view);
  return { host, view };
});
function drawCharts() {
  LIVE.forEach(([, draw, table], i) => {
    const { host, view } = liveViews[i], t = table(draw(host));
    tableOf(view, t.head, t.rows);
  });
}
draws.push(drawCharts);

const firstFullGuarantee = EX.findIndex(r => r.ApprovalFY === 2009 && r.SBA_Appv === r.GrAppv && r.default === 1);
loadExample(firstFullGuarantee >= 0 ? firstFullGuarantee : 0);
