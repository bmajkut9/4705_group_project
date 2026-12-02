import json
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "dashboard" / "model" / "scorer.json"
FIXTURE = HERE / "fixtures" / "scorer_parity.json"


@pytest.fixture(scope="module")
def gaps():
    if not shutil.which("node"):
        pytest.skip("node not installed")
    if not (MODEL.exists() and FIXTURE.exists()):
        pytest.skip("run dashboard/export_model.py first")
    out = subprocess.run(["node", str(HERE / "scorer_parity.js")],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_browser_features_match_training_features(gaps):
    assert gaps["features"], "fixture has no features"
    assert max(gaps["features"].values()) < 1e-12, gaps["features"]


def test_browser_scores_and_shap_match_xgboost(gaps):
    for name, gap in gaps["models"].items():
        assert gap["p"] < 1e-5, (name, gap)
        assert gap["phi"] < 1e-4, (name, gap)
        assert gap["base"] < 1e-5, (name, gap)
