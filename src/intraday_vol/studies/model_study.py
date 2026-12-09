"""Stage 02 library: the team's models run through the validation protocol, nothing re-derived.

Folds, inner split and coverage come from `intraday_vol.validation.protocol`; models, tuning,
scaling and scoring are imported from `intraday_vol.models.fit`,
`intraday_vol.evaluation.metrics` and `intraday_vol.models` (the models owner's code,
unchanged). What this module adds: a development panel that never reads July, the zero-RV and
epsilon policy (D-017), feature selection nested inside each training fold (D-018), the model
selection rule (D-016) and the frozen-configuration files.

Everything that is fitted (selection, scaling, imputation, tuning, early stopping) uses the
training rows of one fold. Scored rows are only used to score.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from intraday_vol.config import ROOT
from intraday_vol.data.ingest import active_build
from intraday_vol.evaluation.metrics import (
    regression_metrics,
    residual_calibration,
    variance_floor,
    variance_predictions,
)
from intraday_vol.features import selection as sel
from intraday_vol.features.build import build_feature_table, feature_config, feature_dir
from intraday_vol.models.baseline import benchmark, historical_rv
from intraday_vol.models.fit import strategy_predictions, temporal_inner, tune_pooled
from intraday_vol.validation.protocol import common_scoring, load_configs, protocol_folds

FAMILY = {"ridge": "linear", "lasso": "linear", "xgboost": "tree"}
MODELS = ["ridge", "lasso", "xgboost"]
ENSEMBLE_MEMBERS = ("ridge", "xgboost")  # stage 04: the simple ensemble
STRATEGIES = ["pooled", "pooled_with_asset_id", "per_asset"]
WORK = ROOT / "data" / "processed" / "stage02"
KEYS = ["asset", "timestamp"]
BASELINE = ("historical_volatility", "benchmark", "none")


@dataclass(frozen=True)
class Policy:
    """Zero-RV rows in training ("keep" or "drop") and the epsilon of y = log(rv + eps)."""

    zero_rv: str
    epsilon: float


POLICIES = {
    "keep_1e-8": Policy("keep", 1e-8),  # the team's current default
    "keep_1e-6": Policy("keep", 1e-6),
    "keep_1e-5": Policy("keep", 1e-5),
    "keep_1e-4": Policy("keep", 1e-4),
    "drop": Policy("drop", 1e-6),
}
DEFAULT_POLICY = "keep_1e-8"


# ----- development panel: no row of July is ever read ---------------------------------------


def _end(cfg, include_test):
    key = "final_test_end_exclusive" if include_test else "final_test_start"
    return pd.Timestamp(cfg["validation"][key], tz=cfg["data"]["timezone"])


def _bars(run_dir, cfg, include_test, columns=None):
    end = _end(cfg, include_test)
    out = {}
    for asset in cfg["data"]["assets"]:
        out[asset] = pd.read_parquet(
            run_dir / "bars" / f"{asset}.parquet",
            columns=columns,
            filters=[("timestamp", "<", end)],
        )
        assert out[asset].timestamp.max() < end
    return out


def feature_cache(run_dir, cfg, include_test=False):
    """Predictor table cached beside the team's feature directory (outside Git)."""
    directory = feature_dir(ROOT, cfg, run_dir.name)
    stem = "predictors_final" if include_test else "predictors_dev"
    path, groups_path = directory / f"{stem}.parquet", directory / f"{stem}_groups.json"
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        table, groups = build_feature_table(_bars(run_dir, cfg, include_test), feature_config(cfg))
        table.to_parquet(path, index=False)
        groups_path.write_text(json.dumps(groups), encoding="utf-8")
    return pd.read_parquet(path), json.loads(groups_path.read_text(encoding="utf-8"))


def load_panel(horizon, cfg, include_test=False, run_dir=None):
    """Features, strict label, past RV for one horizon; rows whose window stays before the end."""
    run_dir = run_dir or active_build(ROOT, cfg)
    end = _end(cfg, include_test)
    table, groups = feature_cache(run_dir, cfg, include_test)
    target = f"rv_fwd_{horizon}"
    targets = pd.read_parquet(
        run_dir / "features" / "targets.parquet",
        columns=KEYS + [target],
        filters=[("timestamp", "<", end)],
    )
    past = pd.concat(
        [
            historical_rv(
                b[["asset", "timestamp", "trade_close", "has_trade", "excluded_interval"]], horizon
            )
            for b in _bars(run_dir, cfg, include_test).values()
        ],
        ignore_index=True,
    )
    data = table.merge(targets, on=KEYS, validate="one_to_one")
    data = data.merge(past, on=KEYS, validate="one_to_one").rename(columns={target: "rv"})
    keep = (
        np.isfinite(data.rv)
        & data.rv.ge(0)
        & (data.timestamp + pd.Timedelta(minutes=horizon) < end)
    )
    data = data.loc[keep].sort_values(KEYS).reset_index(drop=True)
    if not include_test:
        assert data.timestamp.max() < _end(cfg, False), "a row from July was loaded"
    return data, groups


# ----- one fold: policy, nested selection, candidates ---------------------------------------


def all_features(groups, pool="all"):
    if pool == "all":
        return list(groups)
    if pool == "trade_only":  # D-018: everything except the quote-derived `liquidity` group
        return [c for c, g in groups.items() if g != "liquidity"]
    raise ValueError(pool)


def nested_select(train, inner_train, inner_valid, cols, family, seed=42, n_jobs=4):
    """D-018: the team's per-fold selection step, fitted on one fold's training rows only."""

    def array(frame):
        return frame[cols].to_numpy(np.float64, na_value=np.nan)

    x = np.where(np.isfinite(array(train)), array(train), np.nan)
    y = train.y.to_numpy()
    if family == "linear":
        xi = np.where(np.isfinite(array(inner_train)), array(inner_train), np.nan)
        xv = np.where(np.isfinite(array(inner_valid)), array(inner_valid), np.nan)
        inner = sel.Standardized(xi, inner_train.y.to_numpy())
        alpha, _ = sel.tune_penalty(
            "lasso", inner, xv, inner_valid.y.to_numpy(), inner_valid.timestamp.dt.date.to_numpy()
        )
        coef = sel.fit_penalized("lasso", sel.Standardized(x, y), alpha)
        chosen = [c for c, b in zip(cols, coef, strict=False) if b != 0]
    else:
        forest = sel.random_forest(x, y, seed=seed, n_jobs=n_jobs)
        importance = pd.Series(forest.named_steps["model"].feature_importances_, index=cols)
        chosen = sel.cumulative_top(importance)
    if not chosen:
        raise ValueError("nested selection kept no feature")
    return chosen


class FoldContext:
    """Train and score frames of one (horizon, fold) under one policy, with lazy selection."""

    def __init__(self, data, fold, horizon, cfg, settings, policy, groups, n_jobs=4):
        self.h, self.policy, self.groups, self.n_jobs = horizon, policy, groups, n_jobs
        self.settings = {**settings, "epsilon": policy.epsilon, "n_jobs": n_jobs}
        data = data.assign(y=np.log(data.rv + policy.epsilon))
        use = fold.train & (data.rv.gt(0).to_numpy() if policy.zero_rv == "drop" else True)
        self.train = data.loc[use]
        self.score = data.loc[common_scoring(data, fold, settings["min_train_rows"])]
        if self.score.empty:
            raise ValueError("no common scoring support")
        self.inner_train, self.inner_valid = temporal_inner(
            self.train, horizon, settings["inner_fraction"]
        )
        if policy.zero_rv == "keep":  # the shared protocol cut must equal the one the models use
            assert np.array_equal(self.inner_train.index, np.flatnonzero(fold.inner_train))
            assert np.array_equal(self.inner_valid.index, np.flatnonzero(fold.inner_valid))
        eps = policy.epsilon
        self.base, self.mean, self.available = benchmark(self.train, self.score, eps)
        self.floor = variance_floor(self.train.rv, settings["variance_floor_quantile"])
        self._selected, self._tuned = {}, {}

    def columns(self, mode, kind, pool="all", consensus=None):
        cols = all_features(self.groups, pool)
        if mode == "all":
            return cols
        family = FAMILY[kind]
        if mode == "consensus":  # the team's file, fitted on all four folds (inflation table)
            return list(consensus["horizons"][self.h][family])
        key = (family, pool)
        if key not in self._selected:
            self._selected[key] = nested_select(
                self.train,
                self.inner_train,
                self.inner_valid,
                cols,
                family,
                self.settings["seed"],
                self.n_jobs,
            )
        return self._selected[key]

    def tuned(self, kind, cols):
        key = (kind, tuple(cols))
        if key not in self._tuned:
            started = time.perf_counter()
            self._tuned[key] = (
                tune_pooled(self.train, cols, kind, self.h, self.settings),
                time.perf_counter() - started,
            )
        return self._tuned[key]

    def metrics(self, pred, variances=None):
        s = self.settings
        out = regression_metrics(
            self.score.rv,
            pred,
            self.base,
            self.mean,
            s["epsilon"],
            self.floor,
            variances,
            s["reference_epsilon"],
        )
        keep = (
            "n",
            "rmse_log",
            "mae_log",
            "r2_vs_base",
            "r2_oos",
            "spearman",
            "qlike_direct",
            "rmse_log_reference",
            "clip_rate_direct",
        )
        return {k: out[k] for k in keep if k in out}

    def baseline_row(self):
        var = variance_predictions(self.base, self.settings["epsilon"], residual_calibration([]))
        row = self.metrics(self.base, {"direct": var["direct"]})
        return {
            "model": "historical_volatility",
            "strategy": "benchmark",
            "features": "none",
            "pool": "none",
            "n_features": 0,
            **row,
            "runtime_seconds": 0.0,
            "baseline_coverage": float(self.available.mean()),
        }

    def ensemble(self, strategy, mode, members=ENSEMBLE_MEMBERS):
        """Stage 04 (D-024, D-025): the mean of the members' log-RV forecasts, each tuned alone."""
        rows, preds = [], []
        for kind in members:
            rows.append(self.candidate(kind, strategy, mode))
            preds.append(self.last_result.pred.to_numpy())
        pred = np.mean(preds, axis=0)
        self.last_result = self.last_result[["asset", "timestamp", "rv", "y"]].assign(pred=pred)
        return {
            "model": "ensemble",
            "strategy": strategy,
            "features": mode,
            "pool": "all",
            "n_features": rows[0]["n_features"],
            **self.metrics(pred),
            "runtime_seconds": sum(r["runtime_seconds"] for r in rows),
            "params": json.dumps({r["model"]: json.loads(r["params"]) for r in rows}),
        }

    def candidate(self, kind, strategy, mode, pool="all", consensus=None):
        started = time.perf_counter()
        cols = self.columns(mode, kind, pool, consensus)
        chosen, tune_seconds = self.tuned(kind, cols)
        result, _ = strategy_predictions(
            self.train, self.score, cols, strategy, kind, self.h, self.settings, chosen
        )
        variances = {
            c.removeprefix("variance_"): result[c].to_numpy()
            for c in result
            if c.startswith("variance_")
        }
        self.last_result = result
        row = self.metrics(result.pred.to_numpy(), variances)
        return {
            "model": kind,
            "strategy": strategy,
            "features": mode,
            "pool": pool,
            "n_features": len(cols),
            **row,
            "tune_seconds": tune_seconds,
            "runtime_seconds": time.perf_counter() - started,
            "params": json.dumps(chosen),
        }


def fold_contexts(
    horizon, policy_name, n_jobs, cfg=None, settings=None, include_test=False, only=None
):
    """Yield (fold name, FoldContext) for the development folds (never the July one)."""
    cfg, settings = (cfg, settings) if cfg else load_configs()
    data, groups = load_panel(horizon, cfg, include_test)
    folds = protocol_folds(data[KEYS], horizon, cfg, settings, include_test=include_test)
    for fold in folds:
        if only and fold.name not in only:
            continue
        yield (
            fold.name,
            FoldContext(data, fold, horizon, cfg, settings, POLICIES[policy_name], groups, n_jobs),
        )


# ----- the selection rule of D-016 -----------------------------------------------------------

COMPLEXITY = {
    "model": {"har": -1, "lasso": 0, "ridge": 0.5, "xgboost": 1, "ensemble": 2},
    "strategy": {"pooled": 0, "pooled_with_asset_id": 1, "per_asset": 2},
    "features": {"fixed": -1, "nested": 0, "all": 1},
}


def complexity(model, strategy, features):
    """Sort key of D-016: linear before xgboost, fewer fits, selected features, lasso first.

    Stage 04 (D-024) adds HAR (fixed features, sorts first) and the ridge + XGBoost ensemble
    (counts as XGBoost, sorts after it); the order of the stage 02 candidates is unchanged."""
    return (
        int(model in ("xgboost", "ensemble")),
        COMPLEXITY["strategy"][strategy],
        COMPLEXITY["features"][features],
        COMPLEXITY["model"][model],
    )


def apply_selection_rule(metrics, n_folds=4):
    """D-016 on the long table of fold metrics of ONE horizon.

    Columns needed: fold, model, strategy, features, rmse_log. The baseline has model
    "historical_volatility". Returns (table of every candidate, the chosen row or the baseline).
    """
    key = ["model", "strategy", "features"]
    if metrics.features.eq("consensus").any():  # leaky by design: inflation table only
        raise ValueError("consensus rows may not enter the ranking")
    wide = metrics.pivot_table(index=key, columns="fold", values="rmse_log")
    if wide.shape[1] != n_folds or wide.isna().any().any():
        raise ValueError("every candidate needs a score in every fold")
    base = wide.loc[("historical_volatility", "benchmark", "none")]
    table = pd.DataFrame(index=wide.index)
    table["mean_rmse"] = wide.mean(axis=1)
    table["folds_below_baseline"] = (wide.lt(base, axis=1)).sum(axis=1)
    table["eligible"] = (table.mean_rmse < base.mean()) & (table.folds_below_baseline >= 3)
    table.loc[("historical_volatility", "benchmark", "none"), "eligible"] = False
    pool = table[table.eligible]
    table["tied_with_best"] = False
    table["chosen"] = False
    if pool.empty:
        return table.reset_index(), ("historical_volatility", "benchmark", "none")
    best = pool.mean_rmse.idxmin()
    for idx in pool.index:
        d = wide.loc[idx] - wide.loc[best]
        se = d.std(ddof=1) / np.sqrt(len(d))
        table.loc[idx, "tied_with_best"] = idx == best or d.mean() <= se
    tied = table[table.tied_with_best]
    order = sorted(tied.index, key=lambda i: (*complexity(*i), tied.mean_rmse[i]))
    table.loc[order[0], "chosen"] = True
    return table.reset_index(), order[0]


def choose_policy(probe):
    """D-017 on the probe table: columns policy, horizon, fold, rmse_log_reference."""
    wide = probe.pivot_table(
        index="policy", columns=["horizon", "fold"], values="rmse_log_reference"
    )
    mean = wide.mean(axis=1)
    best = mean.idxmin()
    tied = [
        p
        for p in wide.index
        if p == best
        or (wide.loc[p] - wide.loc[best]).mean()
        <= (wide.loc[p] - wide.loc[best]).std(ddof=1) / np.sqrt(wide.shape[1])
    ]
    choice = DEFAULT_POLICY if DEFAULT_POLICY in tied else min(tied, key=mean.get)
    return choice, mean, tied


def load_consensus():
    return yaml.safe_load((ROOT / "configs" / "selected_features.yaml").read_text("utf-8"))
