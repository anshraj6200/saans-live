"""Training, model registry and the champion/challenger promotion gate."""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .config import HOLDOUT_DAYS, KEEP_MODELS, PROMOTE_MAX_WORSE
from .features import feature_columns

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
warnings.filterwarnings("ignore", message=".*eval_set.*is deprecated.*")
PARAMS = dict(learning_rate=0.06, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=7)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _save(booster, path: Path):
    path.write_bytes(gzip.compress(booster.model_to_string().encode(), mtime=0))


def _load(path: Path):
    return lgb.Booster(model_str=gzip.decompress(path.read_bytes()).decode())


def registry(root: Path | None = None) -> dict:
    p = (root or config.MODELS) / "registry.json"
    return json.loads(p.read_text()) if p.exists() else {"champion": None, "models": []}


def save_registry(reg: dict, root: Path | None = None):
    root = root or config.MODELS
    root.mkdir(parents=True, exist_ok=True)
    (root / "registry.json").write_text(json.dumps(reg, indent=1, default=str))


def _mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def train_challenger(f: pd.DataFrame, live: pd.DataFrame | None = None, root: Path | None = None, holdout_days: int = HOLDOUT_DAYS) -> dict:
    """Train a challenger, evaluate it honestly, and promote it only if it passes the gate.

    1. Evaluation model: trained on everything before the last `holdout_days` days, early-stopped
       on the 30 days before that, then scored on the untouched holdout.
    2. Gate: must beat persistence on the holdout; and if the champion has >= 14 days of live
       forecasts inside the holdout, must be no more than 3% worse than the champion on those days.
    3. Deployment model: refit on all data with the chosen number of trees (+ 10%-90% quantile models).
    """
    root = root or config.MODELS
    f = f.dropna(subset=["target_aqi"]).sort_values("target")
    cols = feature_columns(f)
    end = f["target"].max()
    h_start = end - pd.Timedelta(days=holdout_days - 1)
    v_start = h_start - pd.Timedelta(days=30)
    tr, va, ho = f[f["target"] < v_start], f[(f["target"] >= v_start) & (f["target"] < h_start)], f[f["target"] >= h_start]
    if len(tr) < 500 or len(ho) < 50:
        raise RuntimeError(f"Not enough data to train (train={len(tr)}, holdout={len(ho)})")

    m = lgb.LGBMRegressor(n_estimators=800, objective="regression_l1", **PARAMS)
    m.fit(tr[cols], tr["target_aqi"], eval_set=[(va[cols], va["target_aqi"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    n_trees = min(800, max(100, int((m.best_iteration_ or 400) * 1.1)))
    p_ho = m.predict(ho[cols])
    pers = ho["aqi_0"].to_numpy()
    by_h = {int(h): {"mae": _mae(g["target_aqi"], p_ho[ho.index.get_indexer(g.index)]), "persistence_mae": _mae(g["target_aqi"], g["aqi_0"])}
            for h, g in ho.groupby("horizon")}
    ss_res, ss_tot = ((ho["target_aqi"] - p_ho) ** 2).sum(), ((ho["target_aqi"] - ho["target_aqi"].mean()) ** 2).sum()
    metrics = {"holdout_mae": _mae(ho["target_aqi"], p_ho), "persistence_mae": _mae(ho["target_aqi"], pers),
               "holdout_rmse": float(np.sqrt(np.mean((ho["target_aqi"] - p_ho) ** 2))), "r2": float(1 - ss_res / ss_tot),
               "by_horizon": by_h, "n_trees": n_trees}

    # ---- promotion gate ----
    reg = registry(root)
    reasons, passed = [], True
    if metrics["holdout_mae"] >= metrics["persistence_mae"]:
        passed = False
        reasons.append(f"does not beat persistence ({metrics['holdout_mae']:.1f} vs {metrics['persistence_mae']:.1f})")
    else:
        reasons.append(f"beats persistence ({metrics['holdout_mae']:.1f} vs {metrics['persistence_mae']:.1f})")
    if reg["champion"] and live is not None and len(live):
        lv = live[(live["model_version"] == reg["champion"]) & (live["target"] >= h_start)]
        if len(lv) >= 14 * 10:
            key = ho.set_index(["city", "target", "horizon"]).index
            ch_pred = pd.Series(p_ho, index=key)
            lk = pd.MultiIndex.from_arrays([lv["city"].astype(str), lv["target"], lv["horizon"]])
            ch_pred.index = pd.MultiIndex.from_arrays([ch_pred.index.get_level_values(0).astype(str), ch_pred.index.get_level_values(1), ch_pred.index.get_level_values(2)])
            both = ch_pred.reindex(lk).notna().to_numpy()
            if both.sum() >= 50:
                chall = _mae(lv["actual"].to_numpy()[both], ch_pred.reindex(lk).to_numpy()[both])
                champ = _mae(lv["actual"].to_numpy()[both], lv["pred"].to_numpy()[both])
                metrics["head_to_head"] = {"n": int(both.sum()), "challenger_mae": chall, "champion_live_mae": champ}
                if chall > champ * (1 + PROMOTE_MAX_WORSE):
                    passed = False
                    reasons.append(f"worse than champion on the same {int(both.sum())} live forecasts ({chall:.1f} vs {champ:.1f})")
                else:
                    reasons.append(f"matches or beats champion on {int(both.sum())} live forecasts ({chall:.1f} vs {champ:.1f})")

    # ---- deployment model: refit on all data ----
    version = f"v{len(reg['models']) + 1}"
    vdir = root / version
    vdir.mkdir(parents=True, exist_ok=True)
    final = lgb.LGBMRegressor(n_estimators=n_trees, objective="regression_l1", **PARAMS).fit(f[cols], f["target_aqi"])
    _save(final.booster_, vdir / "median.txt.gz")
    for q in (0.1, 0.9):
        qm = lgb.LGBMRegressor(n_estimators=min(n_trees, 400), objective="quantile", alpha=q, **PARAMS).fit(f[cols], f["target_aqi"])
        _save(qm.booster_, vdir / f"q{int(q * 100)}.txt.gz")
    imp = pd.Series(final.booster_.feature_importance("gain"), index=cols)
    (vdir / "meta.json").write_text(json.dumps({"features": cols}, indent=1))

    entry = {"version": version, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": _git_sha(),
             "data_start": f["target"].min().strftime("%Y-%m-%d"), "data_end": end.strftime("%Y-%m-%d"),
             "holdout": [h_start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")], "rows": int(len(f)),
             "metrics": metrics, "gate": {"passed": passed, "reasons": reasons},
             "importance": {k: round(float(v / imp.sum()), 4) for k, v in imp.sort_values(ascending=False).head(12).items()},
             "status": "champion" if passed else "rejected"}
    if passed:
        for e in reg["models"]:
            if e["status"] == "champion":
                e["status"] = "retired"
        reg["champion"] = version
    reg["models"].append(entry)
    # keep only the last few model files (registry entries stay as history)
    keep = {e["version"] for e in reg["models"][-KEEP_MODELS:]} | {reg["champion"]}
    for e in reg["models"]:
        if e["version"] not in keep and (root / e["version"]).exists():
            shutil.rmtree(root / e["version"])
    save_registry(reg, root)
    return entry


def load_champion(root: Path | None = None):
    root = root or config.MODELS
    reg = registry(root)
    if not reg["champion"]:
        return None, None
    v = root / reg["champion"]
    boosters = {k: _load(v / f"{k}.txt.gz") for k in ("median", "q10", "q90")}
    meta = json.loads((v / "meta.json").read_text())
    return reg["champion"], {"boosters": boosters, "features": meta["features"]}
