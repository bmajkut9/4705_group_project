// Prints, as JSON, the largest gaps between dashboard/scorer.js and xgboost on the
// fixture loans that dashboard/export_model.py wrote. Read by test_scorer_parity.py.
const fs = require('fs');
const path = require('path');
const Scorer = require('../dashboard/scorer.js');

const root = path.join(__dirname, '..');
const { meta, models } = JSON.parse(fs.readFileSync(path.join(root, 'dashboard/model/scorer.json')));
const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/scorer_parity.json')));

const gaps = { features: {}, models: {} };
const sameBlank = (a, b) => (a === null) === (b === null);
fixture.raw.forEach((raw, i) => {
  const got = Scorer.features(raw, meta);
  for (const [name, want] of Object.entries(fixture.features[i])) {
    const gap = !sameBlank(got[name], want) ? Infinity
      : typeof want === 'number' ? Math.abs(got[name] - want) : Number(got[name] !== want);
    gaps.features[name] = Math.max(gaps.features[name] ?? 0, gap);
  }
});
for (const [name, model] of Object.entries(models)) {
  const want = fixture.expected[name];
  let p = 0, phi = 0, base = 0;
  fixture.raw.forEach((raw, i) => {
    const x = Scorer.encode(Scorer.features(raw, meta), model, meta);
    const got = Scorer.explain(model, x);
    const contribs = want.contribs[i];
    p = Math.max(p, Math.abs(got.p - want.p[i]));
    got.phi.forEach((v, j) => { phi = Math.max(phi, Math.abs(v - contribs[j])); });
    base = Math.max(base, Math.abs(got.base - contribs[contribs.length - 1]));
  });
  gaps.models[name] = { p, phi, base };
}
console.log(JSON.stringify(gaps));
