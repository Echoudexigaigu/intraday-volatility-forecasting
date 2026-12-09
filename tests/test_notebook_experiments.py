import numpy as np
import pandas as pd

from intraday_vol.evaluation.significance import paired_day_bootstrap
from intraday_vol.studies.extra_experiments import CrossAssetMF


def test_mf_frozen_and_observed_preserved():
    w = pd.DataFrame(
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0], [4.0, 8.0, 12.0]], columns=list("ABC")
    )
    mf = CrossAssetMF(rank=1, iterations=3).fit(w)
    z = pd.DataFrame([[1.0, np.nan, 3.0], [2.0, 4.0, 6.0]], columns=w.columns)
    a = mf.transform(z)
    z.iloc[1] = [100.0, 200.0, 300.0]
    b = mf.transform(z)
    np.testing.assert_allclose(a.iloc[0], b.iloc[0])
    assert a.iloc[0, 0] == 1 and a.iloc[0, 2] == 3 and np.isfinite(a.iloc[0, 1])


def test_paired_day_bootstrap():
    a = pd.DataFrame(
        {
            "asset": ["A", "A"],
            "timestamp": pd.to_datetime(["2021-07-01", "2021-07-02"]),
            "y": [1.0, 2.0],
            "pred": [1.0, 2.0],
        }
    )
    b = a.assign(pred=[2.0, 3.0])
    r = paired_day_bootstrap(a, b, draws=20)
    assert r["ci_low"] == r["ci_high"] == -1.0


def test_notebook_run_reloads_numeric_yaml_keys(tmp_path, monkeypatch):
    import json

    from intraday_vol import notebook_tools as nt

    root = tmp_path
    (root / "configs").mkdir()
    (root / "configs/selected_features.yaml").write_text(
        "horizons:\\n  5: {linear: [rv_5]}\\n".replace("\\n", "\n")
    )
    build = root / "build_a"
    settings = {"epsilon": 1e-8, "n_jobs": 4}
    cfg = {"validation": {"final_test_start": "2021-07-01"}}
    monkeypatch.setattr(nt, "context", lambda: (root, cfg, settings, build))
    signature = {
        "build": build.name,
        "argv": ["--horizons", "5", "--epsilon", "1e-08"],
        "settings": settings,
        "experiment_config": cfg,
        "selected": {"horizons": {5: {"linear": ["rv_5"]}}},
    }
    pointer = root / "results/logs/notebook_runs/epsilon.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({"signature": signature, "key": "saved_run"}))
    out = root / "results/regression/saved_run"
    out.mkdir(parents=True)
    (out / "summary.csv").write_text("model,rmse_log\nridge,0.2\n")
    assert nt.run_regression("epsilon", False, horizons=[5], epsilon=1e-8) == out
    assert nt.run_regression("epsilon", False, horizons=[5], epsilon=1e-7) is None
