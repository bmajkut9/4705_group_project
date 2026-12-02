import numpy as np
import pandas as pd
import pytest

import baselines
import harness
import runs
import split_data
import tabular_icl

ROOT = runs.ROOT
LEAK_COLUMNS = ["Term", "ChgOffDate", "ChgOffPrinGr", "BalanceGross",
                "DisbursementDate", "DisbursementGross", "MIS_Status"]


def bank_frames(seed=0, n=400, n_banks=8):
    rng = np.random.default_rng(seed)
    train = pd.DataFrame({"Bank": rng.choice([f"b{i}" for i in range(n_banks)], n),
                          "default": rng.integers(0, 2, n)})
    val = pd.DataFrame({"Bank": ["b0", "b1", "never_seen"], "default": [0, 1, 0]})
    test = pd.DataFrame({"Bank": ["b2", "never_seen"], "default": [1, 0]})
    return train, val, test


def test_bank_rate_ignores_own_label():
    train, val, test = bank_frames()
    split_data.add_bank_features(train, val.copy(), test.copy())
    flipped = train[["Bank", "default"]].copy()
    flipped.loc[0, "default"] = 1 - flipped.loc[0, "default"]
    split_data.add_bank_features(flipped, val.copy(), test.copy())
    assert flipped.loc[0, "bank_default_rate"] == train.loc[0, "bank_default_rate"]
    assert not np.allclose(flipped["bank_default_rate"], train["bank_default_rate"])


def test_bank_rate_val_test_use_all_of_train_and_blank_unseen():
    train, val, test = bank_frames()
    split_data.add_bank_features(train, val, test)
    n, rate = split_data.bank_stats(train[["Bank", "default"]])
    assert val.loc[0, "bank_default_rate"] == pytest.approx(rate["b0"])
    assert test.loc[0, "bank_default_rate"] == pytest.approx(rate["b2"])
    assert val.loc[0, "log_bank_loans"] == pytest.approx(np.log1p(n["b0"]))
    for part in (val, test):
        assert np.isnan(part.loc[part["Bank"] == "never_seen", "bank_default_rate"]).all()


def test_bank_rate_shrinks_single_loan_bank_toward_prior():
    train = pd.DataFrame({"Bank": ["big"] * 99 + ["tiny"], "default": [0] * 99 + [1]})
    n, rate = split_data.bank_stats(train)
    prior = train["default"].mean()
    assert prior < rate["tiny"] < 1
    assert abs(rate["tiny"] - prior) < abs(1 - prior) / 2


def test_target_encode_train_rate_ignores_own_label():
    train, _, _ = bank_frames()
    key, y = train["Bank"], train["default"]
    base, _, _, _ = harness.target_encode(key, y, [])
    y2 = y.copy()
    y2.iloc[0] = 1 - y2.iloc[0]
    flipped, _, _, _ = harness.target_encode(key, y2, [])
    assert flipped[0] == base[0]
    assert not np.allclose(flipped, base)


def test_target_encode_others_use_train_only():
    train, val, test = bank_frames()
    key, y = train["Bank"], train["default"]
    rates, n = harness.target_encode(key, y, [val["Bank"], test["Bank"]])[1::2]
    prior = y.mean()
    b0 = y[key == "b0"]
    assert rates[0][0] == pytest.approx((b0.sum() + 50 * prior) / (len(b0) + 50))
    assert np.isnan(rates[0][2]) and np.isnan(rates[1][1])
    assert n[0][2] == 0
    other = harness.target_encode(key, y, [val["Bank"], test["Bank"]])[1]
    assert np.allclose(other[0], rates[0], equal_nan=True)


def category_frames():
    cols = {c: ["a", "b"] for c in baselines.CATEGORICAL}
    train = pd.DataFrame({**cols, "x": [1, 2]})
    test = pd.DataFrame({**{c: ["a", "only_in_test"] for c in baselines.CATEGORICAL}, "x": [3, 4]})
    return train, test


def test_to_xgb_unseen_category_is_blank():
    train, test = category_frames()
    cats = {c: sorted(train[c].unique()) for c in baselines.CATEGORICAL}
    X = baselines.to_xgb(test, cats, features=["x"] + baselines.CATEGORICAL)
    for c in baselines.CATEGORICAL:
        assert list(X[c].cat.categories) == ["a", "b"]
        assert X[c].iloc[0] == "a" and pd.isna(X[c].iloc[1])


def test_icl_load_fixes_categories_from_train(tmp_path, monkeypatch):
    train, test = category_frames()
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "val.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    monkeypatch.chdir(tmp_path)
    _, val, tst = tabular_icl.load()
    for part in (val, tst):
        for c in tabular_icl.CATEGORICAL:
            assert list(part[c].cat.categories) == ["a", "b"]
            assert pd.isna(part[c].iloc[1])


@pytest.fixture(scope="module")
def real_splits():
    paths = {n: ROOT / "data" / f"{n}.csv" for n in ("train", "val", "test")}
    if not all(p.exists() for p in paths.values()):
        pytest.skip("data/train.csv, val.csv, test.csv not present")
    return {n: pd.read_csv(p, dtype={"naics_sector": str}) for n, p in paths.items()}


def test_split_fiscal_year_ranges(real_splits):
    fy = {n: (d["ApprovalFY"].min(), d["ApprovalFY"].max()) for n, d in real_splits.items()}
    assert fy == {"train": (2001, 2004), "val": (2005, 2005), "test": (2006, 2010)}


def test_split_loan_ids_disjoint(real_splits):
    ids = {n: set(d["LoanNr_ChkDgt"]) for n, d in real_splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]


def test_no_leak_column_is_a_feature(real_splits):
    for features in (baselines.FEATURES, tabular_icl.FEATURES):
        assert not set(LEAK_COLUMNS) & set(features)
    for d in real_splits.values():
        assert not set(LEAK_COLUMNS) & set(d.columns)


@pytest.fixture
def pool():
    rng = np.random.default_rng(1)
    return pd.DataFrame({"x": rng.normal(size=5000),
                         "default": (rng.random(5000) < 0.2).astype(int)})


def test_draw_context_natural_keeps_pool_default_rate(pool):
    ctx = harness.draw_context(pool, 1000, seed=3, balance=None)
    assert len(ctx) == 1000
    assert ctx["default"].mean() == pytest.approx(pool["default"].mean(), abs=0.01)


def test_draw_context_balance_gives_requested_share(pool):
    ctx = harness.draw_context(pool, 1000, seed=3, balance=0.5)
    assert ctx["default"].mean() == 0.5


def test_draw_context_same_seed_same_rows(pool):
    for balance in (None, 0.5):
        a = harness.draw_context(pool, 500, seed=7, balance=balance)
        b = harness.draw_context(pool, 500, seed=7, balance=balance)
        c = harness.draw_context(pool, 500, seed=8, balance=balance)
        assert a.index.equals(b.index)
        assert not set(a.index) == set(c.index)


def prediction_frame():
    return pd.DataFrame({"LoanNr_ChkDgt": [1, 2, 3], "ApprovalFY": [2006, 2007, 2008],
                         "is_new_business": [0, 1, 0], "default": [0, 1, 1],
                         "p_mean": [0.1, 0.7, 0.4]})


def test_save_predictions_rejects_missing_p_mean(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RESULTS", tmp_path)
    with pytest.raises(ValueError, match="p_mean"):
        runs.save_predictions("r", "test", prediction_frame().drop(columns="p_mean"))
    assert not (tmp_path / "r").exists()


def test_predictions_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RESULTS", tmp_path)
    frame = prediction_frame()
    runs.save_predictions("r1", "test", frame)
    runs.save_predictions("r2", "test", frame.assign(p_mean=0.5))
    got = runs.load_predictions("test")
    assert sorted(got["run"].unique()) == ["r1", "r2"]
    r1 = got[got["run"] == "r1"].reset_index(drop=True)
    assert np.allclose(r1["p"], frame["p_mean"])
    assert r1["LoanNr_ChkDgt"].tolist() == [1, 2, 3]
    assert list(runs.load_predictions("test", runs=["r2"])["run"].unique()) == ["r2"]
