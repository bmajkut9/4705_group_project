// Scores one loan with an exported XGBoost model and explains the score with exact
// TreeSHAP (Lundberg et al. 2020, Algorithm 2). Pure functions; product.js draws the page
// and tests/test_scorer_parity.py checks them against xgboost under node.
const Scorer = (() => {
  const yesNo = v => (v === 'Y' ? 1 : v === 'N' ? 0 : null);
  const isBlank = v => v === null || v === undefined || v === '' || Number.isNaN(v);

  // Raw application fields (sba_clean.csv names) to model features, as code/features.py
  // and split_data.add_bank_features compute them for val and test loans.
  function features(raw, meta) {
    const amount = raw.GrAppv;
    let bucket = null;
    for (let i = 0; i < meta.size_labels.length; i++) {
      const hi = meta.size_bins[i + 1];
      if (amount > meta.size_bins[i] && (hi === null || amount <= hi)) { bucket = meta.size_labels[i]; break; }
    }
    let sector = null;
    if (!isBlank(raw.NAICS)) {
      const two = String(raw.NAICS).slice(0, 2);
      const grouped = meta.sector_groups[two] || two;
      sector = meta.valid_sectors.includes(grouped) ? grouped : null;
    }
    const bank = meta.banks[raw.Bank];
    const log1pNonNeg = v => (isBlank(v) ? null : Math.log1p(Math.max(v, 0)));
    return {
      log_loan_amount: Math.log(amount),
      sba_share: Math.min(Math.max(raw.SBA_Appv / amount, 0), 1),
      log_employees: log1pNonNeg(raw.NoEmp),
      log_jobs_created: log1pNonNeg(raw.CreateJob),
      log_jobs_retained: log1pNonNeg(raw.RetainedJob),
      log_bank_loans: Math.log1p(bank ? bank[0] : 0),
      bank_default_rate: bank ? bank[1] : null,
      is_new_business: { 1: 0, 2: 1 }[raw.NewExist] ?? null,
      is_urban: { 1: 1, 2: 0 }[raw.UrbanRural] ?? null,
      is_franchise: raw.FranchiseCode > 1 ? 1 : 0,
      is_revolving_line: yesNo(raw.RevLineCr),
      is_low_doc: yesNo(raw.LowDoc),
      same_state_bank: isBlank(raw.State) || isBlank(raw.BankState) ? null : Number(raw.State === raw.BankState),
      loan_size_bucket: bucket,
      naics_sector: sector,
      State: isBlank(raw.State) ? null : raw.State,
    };
  }

  // Model input row: numbers as float32 (as xgboost stores them), categories as their
  // train-set code, anything blank or unseen as NaN.
  function encode(feats, model, meta) {
    return model.features.map(name => {
      const v = feats[name];
      if (name in meta.categories) {
        const code = isBlank(v) ? -1 : meta.categories[name].indexOf(v);
        return code < 0 ? NaN : code;
      }
      return isBlank(v) ? NaN : Math.fround(v);
    });
  }

  const isLeaf = (tree, node) => tree.left[node] === -1;

  function goesLeft(tree, node, x) {
    const v = x[tree.feature[node]];
    if (Number.isNaN(v)) return tree.default_left[node] === 1;
    if (tree.categorical[node] === 1) return !tree.right_cats[node].includes(v);
    return v < Math.fround(tree.value[node]);  // JSON holds the float32 threshold in shortest form
  }

  function leafOf(tree, x) {
    let node = 0;
    while (!isLeaf(tree, node)) node = goesLeft(tree, node, x) ? tree.left[node] : tree.right[node];
    return tree.value[node];
  }

  const logit = p => Math.log(p / (1 - p));
  const sigmoid = m => 1 / (1 + Math.exp(-m));

  function margin(model, x) {
    return model.trees.reduce((sum, tree) => sum + leafOf(tree, x), logit(model.base_score));
  }

  // Cover-weighted mean leaf value below each node: the tree's expectation over training data.
  function expectation(tree, node = 0) {
    if (isLeaf(tree, node)) return tree.value[node];
    const [l, r] = [tree.left[node], tree.right[node]];
    return (expectation(tree, l) * tree.cover[l] + expectation(tree, r) * tree.cover[r]) / tree.cover[node];
  }

  // Path elements: feature, zero (share of cover kept when the feature is unknown),
  // one (1 if x follows this branch), weight (permutation weight).
  function extend(path, zero, one, feature) {
    const depth = path.length;
    path.push({ feature, zero, one, weight: depth === 0 ? 1 : 0 });
    for (let i = depth - 1; i >= 0; i--) {
      path[i + 1].weight += one * path[i].weight * (i + 1) / (depth + 1);
      path[i].weight = zero * path[i].weight * (depth - i) / (depth + 1);
    }
  }

  function unwind(path, index) {
    const depth = path.length - 1;
    const { one, zero } = path[index];
    let next = path[depth].weight;
    for (let i = depth - 1; i >= 0; i--) {
      if (one !== 0) {
        const kept = path[i].weight;
        path[i].weight = next * (depth + 1) / ((i + 1) * one);
        next = kept - path[i].weight * zero * (depth - i) / (depth + 1);
      } else {
        path[i].weight = path[i].weight * (depth + 1) / (zero * (depth - i));
      }
    }
    for (let i = index; i < depth; i++) {
      path[i] = { ...path[i + 1], weight: path[i].weight };
    }
    path.pop();
  }

  function unwoundSum(path, index) {
    const depth = path.length - 1;
    const { one, zero } = path[index];
    let next = path[depth].weight;
    let total = 0;
    for (let i = depth - 1; i >= 0; i--) {
      if (one !== 0) {
        const share = next * (depth + 1) / ((i + 1) * one);
        total += share;
        next = path[i].weight - share * zero * (depth - i) / (depth + 1);
      } else {
        total += path[i].weight / zero / ((depth - i) / (depth + 1));
      }
    }
    return total;
  }

  function treeShap(tree, x, phi) {
    (function recurse(node, parentPath, zero, one, feature) {
      const path = parentPath.map(e => ({ ...e }));
      extend(path, zero, one, feature);
      if (isLeaf(tree, node)) {
        for (let i = 1; i < path.length; i++) {
          phi[path[i].feature] += unwoundSum(path, i) * (path[i].one - path[i].zero) * tree.value[node];
        }
        return;
      }
      const left = goesLeft(tree, node, x);
      const [hot, cold] = left ? [tree.left[node], tree.right[node]] : [tree.right[node], tree.left[node]];
      const split = tree.feature[node];
      let [inZero, inOne] = [1, 1];
      const seen = path.findIndex(e => e.feature === split);
      if (seen > 0) {
        ({ zero: inZero, one: inOne } = path[seen]);
        unwind(path, seen);
      }
      recurse(hot, path, inZero * tree.cover[hot] / tree.cover[node], inOne, split);
      recurse(cold, path, inZero * tree.cover[cold] / tree.cover[node], 0, split);
    })(0, [], 1, 1, -1);
  }

  // phi[i] is feature i's contribution in log-odds; base + sum(phi) is the margin.
  function explain(model, x) {
    model.expected ??= model.trees.reduce((s, t) => s + expectation(t), logit(model.base_score));
    const phi = new Array(model.features.length).fill(0);
    for (const tree of model.trees) treeShap(tree, x, phi);
    const m = margin(model, x);
    return { p: sigmoid(m), margin: m, base: model.expected, phi };
  }

  // Index of the first score quantile at or above p.
  function quantileIndex(table, p) {
    let lo = 0, hi = table.score.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (table.score[mid] < p) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  // Default rate among FY2006-10 test loans whose scores sit within `halfWidth` (a share
  // of all loans) of this score's rank.
  function similarRate(table, p, halfWidth) {
    const at = table.loans_below[quantileIndex(table, p)];
    const lo = quantileIndex(table, table.score[table.loans_below.findIndex(v => v >= at - halfWidth)]);
    const hiIdx = table.loans_below.findIndex(v => v >= at + halfWidth);
    const hi = hiIdx < 0 ? table.score.length - 1 : hiIdx;
    const loans = table.loans_below[hi] - (lo ? table.loans_below[lo - 1] : 0);
    const defaults = table.defaults_below[hi] - (lo ? table.defaults_below[lo - 1] : 0);
    return table.default_rate * defaults / loans;
  }

  // Outcome on the test loans of declining the riskiest `share` of them.
  function policy(table, share) {
    const i = table.loans_below.findIndex(v => v >= 1 - share);
    const approved = table.loans_below[i], defaultsApproved = table.defaults_below[i];
    const caught = 1 - defaultsApproved;
    return {
      cutoff: table.score[i],
      caught,
      approvedRate: table.default_rate * defaultsApproved / approved,
      declinedRate: share > 0 ? table.default_rate * caught / (1 - approved) : null,
    };
  }

  const percentile = (table, p) => table.loans_below[quantileIndex(table, p)];

  const score = (model, x) => sigmoid(margin(model, x));

  return { features, encode, explain, score, similarRate, policy, percentile, logit, sigmoid };
})();

if (typeof module !== 'undefined') module.exports = Scorer;
