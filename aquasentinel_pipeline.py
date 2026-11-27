#!/usr/bin/env python3
# =============================================================================
# AquaSentinel: persistence-first, regime-aware evaluation of next-day
# dissolved-oxygen forecasting on a single-pond deployment log.
#
# This single file reproduces every number reported in the manuscript and
# writes the four manuscript figures. Run it from a folder that contains the
# deployment CSV. Outputs (figures, tables, summary.json) go to ./artifacts.
#
#   python aquasentinel_pipeline.py
#
# Requirements: numpy, pandas, matplotlib, scikit-learn, catboost, xgboost
# =============================================================================

import os, json, math, warnings, pickle, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor
import xgboost as xgb

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

OUT = Path(os.environ.get("AQUASENTINEL_OUT", "artifacts"))
FIGDIR = OUT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# --- locate the deployment log ------------------------------------------------
DATA_CANDIDATES = [
    "Mohanlaganj_Pond1-120Days_log.csv",
    "Mohanlaganj Pond1-120Days log.csv",
    "/mnt/data/Mohanlaganj_Pond1-120Days_log.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if Path(p).is_file()), None)
if DATA_PATH is None:
    raise FileNotFoundError("Place the deployment-log CSV next to this script.")
print(f"Data path : {DATA_PATH}")
print(f"Out dir   : {OUT.resolve()}")

# =============================================================================
# 1. LOAD AND AUDIT
# =============================================================================
df = pd.read_csv(DATA_PATH)
if "Mortality_pct" in df.columns and "Mortality" not in df.columns:
    df = df.rename(columns={"Mortality_pct": "Mortality"})
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Date", "Day"]).reset_index(drop=True)

required = ["Date", "Day", "Season", "DO_mg_L", "Aerator_On", "Weather"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

do_lag1_acf = float(np.corrcoef(df.DO_mg_L.values[:-1], df.DO_mg_L.values[1:])[0, 1])
print(f"Rows {len(df)} | Columns {len(df.columns)} | "
      f"{df.Date.min().date()} to {df.Date.max().date()}")
print(f"Season counts: {df.Season.value_counts().to_dict()}")
print(f"DO mean={df.DO_mg_L.mean():.2f} sd={df.DO_mg_L.std():.2f} | lag-1 ACF={do_lag1_acf:.3f}")

# =============================================================================
# 2. FEATURE ENGINEERING (leakage-controlled)
# =============================================================================
SENSOR = ["Water_Temp_C", "Air_Temp_C", "Humidity_pct", "Rain_mm", "pH",
          "DO_mg_L", "Ammonia_mg_L", "Nitrate_mg_L", "Turbidity_NTU"]
OPS = ["Feed_kg", "Fish_Weight_g", "Mortality", "Aerator_On"]
VISION = ["Vision_Count"] if "Vision_Count" in df.columns else []
BASE = SENSOR + OPS + VISION

# Composite operational outputs and identifiers are never used as predictors.
BANNED_EXACT = {"Risk_Level", "WQI", "Disease_Risk", "Fish_Health_Index",
                "y_DO", "hypoxia_proxy", "target_season",
                "Date", "Pond_ID", "Season", "Weather"}
BANNED_PREFIX = ("Risk_Level", "WQI", "Disease_Risk", "Fish_Health_Index")


def engineer(d0):
    d = d0.copy().sort_values("Day").reset_index(drop=True)
    doy = d["Date"].dt.dayofyear
    d["DOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["DOY_cos"] = np.cos(2 * np.pi * doy / 365.25)
    d["Aerator_On"] = d["Aerator_On"].astype(int)
    for w in ("Clear", "Cloudy", "Rainy"):
        d[f"Weather_{w}"] = (d["Weather"] == w).astype(int)
    for c in BASE:
        d[f"{c}_lag1"] = d[c].shift(1)
        d[f"{c}_lag2"] = d[c].shift(2)
        d[f"{c}_roll3"] = d[c].rolling(3, min_periods=1).mean()
        d[f"{c}_roll7"] = d[c].rolling(7, min_periods=1).mean()
        d[f"{c}_roll7_std"] = d[c].rolling(7, min_periods=1).std().fillna(0.0)
    d["y_DO"] = d["DO_mg_L"].shift(-1)          # next-day target
    d["hypoxia_proxy"] = (d["y_DO"] < 3.8).astype(int)
    d["target_season"] = d["Season"].shift(-1)
    return d.iloc[2:-1].reset_index(drop=True)   # drop rows with NaN lags/target


def feature_list(d):
    cal = ["Day", "Month", "DOY_sin", "DOY_cos",
           "Weather_Clear", "Weather_Cloudy", "Weather_Rainy"]
    cols = list(BASE) + cal
    for c in BASE:
        cols += [f"{c}_lag1", f"{c}_lag2", f"{c}_roll3", f"{c}_roll7", f"{c}_roll7_std"]
    cols = list(dict.fromkeys(cols))
    return [c for c in cols if c not in BANNED_EXACT and not c.startswith(BANNED_PREFIX)]


dfeat = engineer(df)
feats = feature_list(dfeat)
X = dfeat[feats].to_numpy(dtype=float)
y = dfeat["y_DO"].to_numpy(dtype=float)
hyp = dfeat["hypoxia_proxy"].to_numpy(dtype=int)
target_season = dfeat["target_season"].to_numpy()
origin_do = dfeat["DO_mg_L"].to_numpy(dtype=float)
do_idx = feats.index("DO_mg_L")

n = len(dfeat)
DEV_END = int(np.floor(0.80 * n))                # 80% development, 20% stress
print(f"Forecast rows after lagging: {n} | features: {len(feats)} | "
      f"development rows: {DEV_END} | stress rows: {n - DEV_END}")

# =============================================================================
# 3. EXPANDING-WINDOW FOLDS (chronological, no shuffling)
# =============================================================================
N_FOLDS = 5
MIN_TRAIN = int(np.floor(0.50 * DEV_END))
bounds = np.linspace(MIN_TRAIN, DEV_END, N_FOLDS + 1).astype(int)
assert np.all(np.diff(bounds) > 0)
test_idx = np.arange(DEV_END, n)                 # held-out stress block
X_test, y_test = X[test_idx], y[test_idx]
print(f"Fold bounds: {bounds.tolist()} | primary OOS rows: {DEV_END - MIN_TRAIN} "
      f"({dfeat.Date.iloc[MIN_TRAIN].date()} to {dfeat.Date.iloc[DEV_END-1].date()})")


def rmse(a, b): return float(np.sqrt(mean_squared_error(a, b)))
def mae(a, b):  return float(mean_absolute_error(a, b))
def r2(a, b):   return float(r2_score(a, b))


def season_climatology_predict(train_end, test_indices):
    train_y = y[:train_end]
    means = pd.Series(train_y).groupby(pd.Series(target_season[:train_end])).mean().to_dict()
    gmean = float(np.mean(train_y))
    return np.array([means.get(s, gmean) for s in target_season[test_indices]], dtype=float)


def make_models():
    return {
        "Ridge": Ridge(alpha=1.0),
        "DecisionTree": DecisionTreeRegressor(max_depth=4, random_state=SEED),
        "RandomForest": RandomForestRegressor(n_estimators=150, max_depth=6,
                                              random_state=SEED, n_jobs=-1),
        "CatBoost": CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05,
                                      random_seed=SEED, verbose=0),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                                    random_state=SEED, n_jobs=-1,
                                    objective="reg:squarederror"),
    }


TREE_MODELS = ["DecisionTree", "RandomForest", "CatBoost", "XGBoost"]
model_names = ["Persistence", "SeasonalClimatology", "Ridge",
               "DecisionTree", "RandomForest", "CatBoost", "XGBoost"]

# =============================================================================
# 4. STREAM P: primary point-forecast evaluation
# =============================================================================
records = []
for f in range(N_FOLDS):
    a, b = bounds[f], bounds[f + 1]
    tr, te = np.arange(0, a), np.arange(a, b)
    ytr = y[tr]
    preds = {"Persistence": X[te, do_idx],
             "SeasonalClimatology": season_climatology_predict(a, te)}
    models = make_models()
    scaler = StandardScaler().fit(X[tr])
    models["Ridge"].fit(scaler.transform(X[tr]), ytr)
    preds["Ridge"] = models["Ridge"].predict(scaler.transform(X[te]))
    for m in TREE_MODELS:
        models[m].fit(X[tr], ytr)
        preds[m] = models[m].predict(X[te])
    for i, idx in enumerate(te):
        rec = {"fold": f + 1, "index": int(idx), "Date": dfeat.Date.iloc[idx],
               "Season": str(target_season[idx]), "DO_origin": float(origin_do[idx]),
               "y": float(y[idx])}
        for m in model_names:
            rec[m] = float(preds[m][i])
        records.append(rec)

oos = pd.DataFrame(records).sort_values("index").reset_index(drop=True)
pooled_y = oos["y"].to_numpy()
pooled_preds = {m: oos[m].to_numpy() for m in model_names}

model_summary = pd.DataFrame([{
    "Model": m, "OOS RMSE": rmse(pooled_y, pooled_preds[m]),
    "OOS MAE": mae(pooled_y, pooled_preds[m]), "OOS R2": r2(pooled_y, pooled_preds[m])}
    for m in model_names]).sort_values("OOS RMSE").reset_index(drop=True)
print("\n[Stream P] pooled OOS")
print(model_summary.round(3).to_string(index=False))

per_fold = []
for f, grp in oos.groupby("fold"):
    row = {"fold": f, "n": len(grp)}
    for m in model_names:
        row[m] = rmse(grp["y"].to_numpy(), grp[m].to_numpy())
    per_fold.append(row)
per_fold_df = pd.DataFrame(per_fold).set_index("fold")

# =============================================================================
# 5. STATISTICAL TESTS: Diebold-Mariano + Holm, moving-block bootstrap CI
# =============================================================================
def dm_test(y_true, p_base, p_alt, lag=1):
    d = (y_true - p_base) ** 2 - (y_true - p_alt) ** 2
    n_ = len(d)
    dbar = float(np.mean(d))
    hac = float(np.var(d, ddof=1))
    for k in range(1, min(lag, n_ - 1) + 1):
        hac += 2.0 * float(np.cov(d[k:], d[:-k], ddof=1)[0, 1])
    hac = max(hac, 1e-12)
    stat = dbar / math.sqrt(hac / n_)
    return float(stat), float(math.erfc(abs(stat) / math.sqrt(2.0)))


def blocked_bootstrap_ci(y_true, p_base, p_alt, block=3, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n_ = len(y_true)
    n_blocks = int(np.ceil(n_ / block))
    starts = np.arange(0, max(1, n_ - block + 1))
    diffs = np.empty(B)
    for i in range(B):
        s = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(j, min(j + block, n_)) for j in s])[:n_]
        diffs[i] = rmse(y_true[idx], p_base[idx]) - rmse(y_true[idx], p_alt[idx])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


alt_models = [m for m in model_names if m != "Persistence"]
raw_p, stats_rows = {}, []
for m in alt_models:
    stat, p = dm_test(pooled_y, pooled_preds["Persistence"], pooled_preds[m], lag=1)
    raw_p[m] = p
    obs = rmse(pooled_y, pooled_preds["Persistence"]) - rmse(pooled_y, pooled_preds[m])
    lo, hi = blocked_bootstrap_ci(pooled_y, pooled_preds["Persistence"], pooled_preds[m])
    stats_rows.append({"Model": m, "DM": stat, "p_raw": p,
                       "RMSE_diff_observed": obs, "CI95_low": lo, "CI95_high": hi})

ordered = sorted(raw_p.items(), key=lambda kv: kv[1])
K = len(ordered)
holm, running = {}, 0.0
for rank, (m, p) in enumerate(ordered, start=1):
    running = max(running, min(1.0, (K - rank + 1) * p))
    holm[m] = running
stats_df = pd.DataFrame(stats_rows)
stats_df["p_Holm"] = stats_df["Model"].map(holm)
stats_df["DM_significant_Holm_0.05"] = stats_df["p_Holm"] < 0.05
print("\n[Stats] DM vs persistence (Holm-corrected)")
print(stats_df.sort_values("p_raw").round(4).to_string(index=False))

# =============================================================================
# 6. FEATURE SUFFICIENCY (nested, RF fixed)
# =============================================================================
DO_cols = [f for f in feats if f == "DO_mg_L" or f.startswith("DO_mg_L_")]
OTHER_SENSOR_cols = [f for f in feats
                     if any(f == c or f.startswith(c + "_") for c in SENSOR) and f not in DO_cols]
OPS_cols = [f for f in feats if any(f == c or f.startswith(c + "_") for c in OPS + VISION)]
feature_groups = {
    "DO_history": DO_cols,
    "DO_plus_other_sensors": DO_cols + OTHER_SENSOR_cols,
    "Sensors_plus_ops": DO_cols + OTHER_SENSOR_cols + OPS_cols,
    "Full": feats.copy(),
}
ablation_rows = []
for g, cols in feature_groups.items():
    idxs = [feats.index(c) for c in cols]
    pooled_pred, fold_rmse = [], []
    for f in range(N_FOLDS):
        a, b = bounds[f], bounds[f + 1]
        rf = RandomForestRegressor(n_estimators=200, max_depth=6,
                                   random_state=SEED, n_jobs=-1).fit(X[:a, idxs], y[:a])
        yp = rf.predict(X[a:b, idxs])
        pooled_pred.append(yp)
        fold_rmse.append(rmse(y[a:b], yp))
    pooled_pred = np.concatenate(pooled_pred)
    ablation_rows.append({"Feature group": g, "n_features": len(cols),
                          "Pooled OOS RMSE": rmse(pooled_y, pooled_pred),
                          "Fold RMSE mean": float(np.mean(fold_rmse)),
                          "Fold RMSE SD": float(np.std(fold_rmse))})
ablation_df = pd.DataFrame(ablation_rows)
print("\n[Feature sufficiency]")
print(ablation_df.round(3).to_string(index=False))

# =============================================================================
# 7. FORECAST-ORIGIN REGIMES
# =============================================================================
oos["OriginState"] = np.where(
    oos["DO_origin"] < 3.8, "Low (<3.8)",
    np.where(oos["DO_origin"] < 4.5, "Attention (3.8-4.5)", "Stable (>=4.5)"))


def conditional_table(group_col):
    rows = []
    for key, grp in oos.groupby(group_col, sort=False):
        yt, yp = grp["y"].to_numpy(), grp["Persistence"].to_numpy()
        row = {group_col: key, "n": len(grp),
               "Persistence_RMSE": rmse(yt, yp), "Persistence_MAE": mae(yt, yp)}
        for m in ["RandomForest", "CatBoost", "XGBoost"]:
            ym = grp[m].to_numpy()
            row[f"{m}_RMSE"] = rmse(yt, ym)
            row[f"{m}_gap"] = row["Persistence_RMSE"] - row[f"{m}_RMSE"]
            row[f"{m}_win_rate"] = float(np.mean(np.abs(yt - ym) < np.abs(yt - yp)))
        rows.append(row)
    return pd.DataFrame(rows)


season_df = conditional_table("Season")
state_df = conditional_table("OriginState")
print("\n[Origin-state regimes]")
print(state_df.round(3).to_string(index=False))

# =============================================================================
# 8. STREAM C: chronological split-conformal intervals
# =============================================================================
LEVELS = [0.80, 0.90, 0.95]
CALIB_FRACTION = 0.20


def conformal_radius(abs_resid, level):
    n_cal = len(abs_resid)
    k = min(max(int(np.ceil((n_cal + 1) * level)), 1), n_cal)
    return float(np.sort(abs_resid)[k - 1])


streamC_records = []
for f in range(N_FOLDS):
    a, b = bounds[f], bounds[f + 1]
    calib_size = max(8, int(np.floor(CALIB_FRACTION * a)))
    fit_end = a - calib_size
    tr, cal, te = np.arange(0, fit_end), np.arange(fit_end, a), np.arange(a, b)
    if len(cal) < 5:
        continue
    rf_c = RandomForestRegressor(n_estimators=200, max_depth=6,
                                 random_state=SEED, n_jobs=-1).fit(X[tr], y[tr])
    cal_resid = np.abs(y[cal] - rf_c.predict(X[cal]))
    test_pred = rf_c.predict(X[te])
    for j, idx in enumerate(te):
        rec = {"fold": f + 1, "index": int(idx), "y": float(y[idx]),
               "point": float(test_pred[j]),
               "OriginState": str(np.where(origin_do[idx] < 3.8, "Low (<3.8)",
                                  np.where(origin_do[idx] < 4.5, "Attention (3.8-4.5)",
                                           "Stable (>=4.5)")))}
        for level in LEVELS:
            q = conformal_radius(cal_resid, level)
            rec[f"lo_{int(level*100)}"] = float(test_pred[j] - q)
            rec[f"hi_{int(level*100)}"] = float(test_pred[j] + q)
        streamC_records.append(rec)
streamC = pd.DataFrame(streamC_records)


def coverage_at(dd, level):
    lo, hi = dd[f"lo_{level}"], dd[f"hi_{level}"]
    return float(np.mean((dd.y >= lo) & (dd.y <= hi))), float(np.mean(hi - lo))


calibration_overall = pd.DataFrame([{
    "Nominal %": lvl, "Observed %": 100 * coverage_at(streamC, lvl)[0],
    "Mean width (mg/L)": coverage_at(streamC, lvl)[1], "n": len(streamC)}
    for lvl in [int(l * 100) for l in LEVELS]])

multi_state_cov_df = pd.DataFrame([{
    "level": lvl, "OriginState": state, "coverage": 100 * coverage_at(g, lvl)[0],
    "width": coverage_at(g, lvl)[1], "n": len(g)}
    for lvl in [int(l * 100) for l in LEVELS]
    for state, g in streamC.groupby("OriginState", sort=False)])
print("\n[Stream C] pooled calibration")
print(calibration_overall.round(2).to_string(index=False))

# =============================================================================
# 9. PRE-MONSOON to EARLY-MONSOON UNCERTAINTY TRANSFER
# =============================================================================
pre_idx = np.where(target_season == "Pre-Monsoon")[0]
mon_idx = np.where(target_season == "Monsoon")[0]
N_TRANS_CAL = N_TRANS_TEST = 12
cal_start = int(pre_idx[-N_TRANS_CAL])
cal_idx = np.arange(cal_start, int(pre_idx[-1]) + 1)
fit_idx = np.arange(0, cal_start)
trans_test_idx = mon_idx[:N_TRANS_TEST]

rf_transition = RandomForestRegressor(n_estimators=150, max_depth=6,
                                      random_state=SEED, n_jobs=-1).fit(X[fit_idx], y[fit_idx])
cal_res_t = np.abs(y[cal_idx] - rf_transition.predict(X[cal_idx]))
pred_t = rf_transition.predict(X[trans_test_idx])
transition_df = pd.DataFrame([{
    "Nominal %": int(level * 100),
    "Observed %": 100 * float(np.mean((y[trans_test_idx] >= pred_t - conformal_radius(cal_res_t, level)) &
                                      (y[trans_test_idx] <= pred_t + conformal_radius(cal_res_t, level)))),
    "Mean width (mg/L)": float(2 * conformal_radius(cal_res_t, level)),
    "n_cal": len(cal_idx), "n_test": len(trans_test_idx)} for level in LEVELS])
transition_summary = {
    "fit_n": len(fit_idx), "cal_n": len(cal_idx), "test_n": len(trans_test_idx),
    "RF_RMSE": rmse(y[trans_test_idx], pred_t),
    "Persistence_RMSE": rmse(y[trans_test_idx], X[trans_test_idx, do_idx])}
print("\n[Transfer] pre-monsoon to early-monsoon")
print(transition_df.round(2).to_string(index=False))

# =============================================================================
# 10. STRESS TEST + SECONDARY DIAGNOSTICS (proxy alert, CUSUM, surrogate)
# =============================================================================
trainval = np.arange(0, DEV_END)
Xtrv, ytrv = X[trainval], y[trainval]
sc = StandardScaler().fit(Xtrv)
final_models = make_models()
pred_final = {"Persistence": X_test[:, do_idx],
              "SeasonalClimatology": season_climatology_predict(len(trainval), test_idx)}
final_models["Ridge"].fit(sc.transform(Xtrv), ytrv)
pred_final["Ridge"] = final_models["Ridge"].predict(sc.transform(X_test))
for m in TREE_MODELS:
    final_models[m].fit(Xtrv, ytrv)
    pred_final[m] = final_models[m].predict(X_test)
stress_df = pd.DataFrame([{"Model": m, "Stress RMSE": rmse(y_test, pred_final[m]),
                           "Stress MAE": mae(y_test, pred_final[m]),
                           "Stress R2": r2(y_test, pred_final[m])}
                          for m in model_names]).sort_values("Stress RMSE").reset_index(drop=True)

calib_size = max(8, int(np.floor(CALIB_FRACTION * len(trainval))))
tr_s = np.arange(0, len(trainval) - calib_size)
cal_s = np.arange(len(trainval) - calib_size, len(trainval))
rf_st = RandomForestRegressor(n_estimators=200, max_depth=6,
                              random_state=SEED, n_jobs=-1).fit(Xtrv[tr_s], ytrv[tr_s])
cal_res = np.abs(ytrv[cal_s] - rf_st.predict(Xtrv[cal_s]))
pt_st = rf_st.predict(X_test)
stress_uq_df = pd.DataFrame([{
    "Nominal %": int(level * 100),
    "Observed %": 100 * float(np.mean((y_test >= pt_st - conformal_radius(cal_res, level)) &
                                      (y_test <= pt_st + conformal_radius(cal_res, level)))),
    "Mean width": float(2 * conformal_radius(cal_res, level)),
    "n_cal": len(cal_s), "n_test": len(y_test)} for level in LEVELS])

# proxy alert trade-off
gate = streamC.copy().sort_values(["fold", "index"]).reset_index(drop=True)
gate["proxy_true"] = hyp[gate["index"].to_numpy()].astype(int)


def alert_stats(yt, alert):
    tp = int(((yt == 1) & (alert == 1)).sum()); fp = int(((yt == 0) & (alert == 1)).sum())
    fn = int(((yt == 1) & (alert == 0)).sum()); tn = int(((yt == 0) & (alert == 0)).sum())
    return {"recall": tp / max(tp + fn, 1), "FAR": fp / max(fp + tn, 1)}


trade = []
for thr in np.arange(3.4, 4.81, 0.2):
    plain = (gate["point"] < thr).astype(int).to_numpy()
    gated = ((gate["point"] < thr) & (gate["lo_90"] < 3.8)).astype(int).to_numpy()
    a_ = alert_stats(gate["proxy_true"].to_numpy(), plain)
    b_ = alert_stats(gate["proxy_true"].to_numpy(), gated)
    trade.append({"Threshold": round(float(thr), 1), "Plain recall": a_["recall"],
                  "Plain FAR": a_["FAR"], "Gated recall": b_["recall"], "Gated FAR": b_["FAR"]})
tradeoff_df = pd.DataFrame(trade)


def cusum_stream(Xseen, yseen, Xstream, ystream, n_est=150, max_d=6):
    m = RandomForestRegressor(n_estimators=n_est, max_depth=max_d,
                              random_state=SEED, n_jobs=-1).fit(Xseen, yseen)
    res = np.abs(yseen - m.predict(Xseen))
    mu = max(float(res.mean()), 1e-9)
    slack, threshold = 0.5 * mu, 3.0 * mu
    C, errs, retrains = 0.0, [], 0
    DX, DY = list(Xseen), list(yseen)
    for i in range(len(Xstream)):
        p = float(m.predict(Xstream[i:i + 1])[0])
        errs.append(abs(float(ystream[i]) - p))
        C = max(0.0, C + errs[-1] - mu - slack)
        DX.append(Xstream[i]); DY.append(ystream[i])
        if C > threshold:
            m = RandomForestRegressor(n_estimators=n_est, max_depth=max_d,
                                      random_state=SEED, n_jobs=-1).fit(np.asarray(DX), np.asarray(DY))
            mu = max(float(np.mean(np.abs(np.asarray(DY) - m.predict(np.asarray(DX))))), 1e-9)
            threshold, C, retrains = 3.0 * mu, 0.0, retrains + 1
    return np.asarray(errs), retrains


static_all, adaptive_all, retrain_total = [], [], 0
for f in range(N_FOLDS):
    a, b = bounds[f], bounds[f + 1]
    m = RandomForestRegressor(n_estimators=150, max_depth=6,
                              random_state=SEED, n_jobs=-1).fit(X[:a], y[:a])
    static_all.extend(np.abs(y[a:b] - m.predict(X[a:b])))
    ea, nr = cusum_stream(X[:a], y[:a], X[a:b], y[a:b])
    adaptive_all.extend(ea); retrain_total += nr
cusum_summary = {"static_MAE": float(np.mean(static_all)),
                 "adaptive_MAE": float(np.mean(adaptive_all)),
                 "retrain_total": int(retrain_total)}

rf_teacher = RandomForestRegressor(n_estimators=150, max_depth=6,
                                   random_state=SEED, n_jobs=-1).fit(Xtrv, ytrv)
surrogate = DecisionTreeRegressor(max_depth=4, random_state=SEED).fit(Xtrv, rf_teacher.predict(Xtrv))
with open(OUT / "_rf_teacher.pkl", "wb") as fh: pickle.dump(rf_teacher, fh)
with open(OUT / "_rf_surrogate.pkl", "wb") as fh: pickle.dump(surrogate, fh)
teacher_kb = os.path.getsize(OUT / "_rf_teacher.pkl") / 1024
surrogate_kb = os.path.getsize(OUT / "_rf_surrogate.pkl") / 1024
print(f"\n[Secondary] CUSUM {cusum_summary} | surrogate {surrogate_kb:.2f} KB vs "
      f"RF {teacher_kb:.1f} KB ({teacher_kb/max(surrogate_kb,1e-9):.0f}x)")

# =============================================================================
# 11. FIGURES  (research-article style; legends sit in the UPPER empty area)
# =============================================================================
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    "font.size": 12.0, "axes.titlesize": 13.5, "axes.titleweight": "bold",
    "axes.labelsize": 12.0, "axes.edgecolor": "#3a3a3a", "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": "#e2e6ea", "grid.linewidth": 0.8,
    "xtick.color": "#3a3a3a", "ytick.color": "#3a3a3a", "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "legend.frameon": True, "legend.framealpha": 0.96,
    "legend.edgecolor": "#c2c8ce", "legend.fontsize": 10.5, "legend.borderpad": 0.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
})
NAVY, RED, AMBER, GREEN = "#1f3a5f", "#c1435a", "#e0a13c", "#5b8f74"
GREY, SEA, DIAG = "#9aa3ac", "#2f6f8f", "#5a5a5a"


def despine(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_axisbelow(True)


# ---- FIG 1: overview (timeline + primary OOS bar) ---------------------------
fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.4, 4.6),
                               gridspec_kw={"width_ratios": [1.6, 1.0]})
d = dfeat
axA.axhspan(3.0, 3.8, color="#f3d9d4", alpha=0.55, zorder=0)
oos0 = dfeat.Date.iloc[MIN_TRAIN]; oos1 = dfeat.Date.iloc[DEV_END - 1]
stress0 = dfeat.Date.iloc[DEV_END]
axA.axvspan(oos0, oos1, color="#dbe7f0", alpha=0.7, zorder=1, label="Primary OOS window")
axA.axvspan(stress0, d.Date.iloc[-1], color="#e7efe3", alpha=0.85, zorder=1, label="Stress-test window")
axA.plot(d.Date, d.DO_mg_L, color=SEA, lw=1.7, zorder=3, label="Observed DO")
axA.axhline(3.8, color="#b1493f", lw=1.3, ls=(0, (4, 3)), zorder=2, label="Hypoxia proxy 3.8 mg/L")
axA.set_ylabel("Dissolved oxygen (mg/L)"); axA.set_xlabel("Forecast-origin date")
axA.set_title("(a)  Daily DO and evaluation windows", loc="left", pad=8)
axA.set_ylim(3.2, 9.1); axA.margins(x=0.01)                 # extra top band for legend
axA.xaxis.set_major_locator(mdates.MonthLocator())
axA.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
# legend UP in the clear top band, laid out horizontally
axA.legend(loc="upper left", ncol=2, handlelength=1.7, columnspacing=1.5,
           borderaxespad=0.4, fontsize=9.8)
despine(axA)

rm = model_summary.set_index("Model")["OOS RMSE"].to_dict()
order = ["Ridge", "DecisionTree", "SeasonalClimatology", "RandomForest", "CatBoost", "XGBoost", "Persistence"]
disp = {"Ridge": "Ridge", "DecisionTree": "Decision tree", "SeasonalClimatology": "Seasonal clim.",
        "RandomForest": "Random forest", "CatBoost": "CatBoost", "XGBoost": "XGBoost", "Persistence": "Persistence"}
vals = [rm[k] for k in order]
cols = [GREY, GREY, GREY, GREEN, AMBER, RED, NAVY]
yb = np.arange(len(order))
axB.barh(yb, vals, color=cols, edgecolor="white", height=0.74, zorder=3)
axB.axvline(rm["Persistence"], color=NAVY, ls=(0, (3, 3)), lw=1.3, zorder=2)
axB.set_yticks(yb); axB.set_yticklabels([disp[k] for k in order])
for yi, v in zip(yb, vals):
    axB.text(v + 0.025, yi, f"{v:.3f}", va="center", ha="left", fontsize=9.6, color="#333")
axB.set_xlim(0, max(vals) * 1.19); axB.set_xlabel("Pooled OOS RMSE (mg/L)")
axB.set_title("(b)  Primary OOS accuracy", loc="left", pad=8)
axB.text(rm["Persistence"] + 0.02, len(order) - 0.5, "persistence baseline",
         color=NAVY, fontsize=9.4, ha="left", va="center", style="italic")
despine(axB); axB.grid(axis="y", visible=False)
fig.subplots_adjust(wspace=0.30)
fig.savefig(FIGDIR / "fig1_overview.png"); plt.close(fig)

# ---- FIG 2: origin-state point performance ----------------------------------
osr = {r["OriginState"]: r for r in state_df.to_dict("records")}
states = ["Stable (>=4.5)", "Attention (3.8-4.5)", "Low (<3.8)"]
labels = ["Stable\n(>= 4.5)", "Attention\n(3.8 to 4.5)", "Low\n(< 3.8)"]
series = [("Persistence", "Persistence_RMSE", NAVY), ("Random forest", "RandomForest_RMSE", GREEN),
          ("CatBoost", "CatBoost_RMSE", AMBER), ("XGBoost", "XGBoost_RMSE", RED)]
fig, ax = plt.subplots(figsize=(9.2, 4.9))
xx = np.arange(len(states)); w = 0.20
for i, (lab, key, c) in enumerate(series):
    vv = [osr[s][key] for s in states]
    bars = ax.bar(xx + (i - 1.5) * w, vv, w, label=lab, color=c, edgecolor="white", zorder=3)
    for bb, v in zip(bars, vv):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center",
                va="bottom", fontsize=8.6, color="#333")
ax.set_xticks(xx); ax.set_xticklabels(labels)
ax.set_ylabel("OOS RMSE (mg/L)")
ax.set_title("Forecast accuracy by forecast-origin DO state", loc="left", pad=8)
ax.set_ylim(0, 1.34)                                        # headroom for a top legend
# legend UP inside the top band, horizontal
ax.legend(loc="upper center", ncol=4, columnspacing=1.4, handlelength=1.4,
          borderaxespad=0.5, fontsize=10.0)
despine(ax); ax.grid(axis="x", visible=False)
fig.savefig(FIGDIR / "fig2_origin_state_performance.png"); plt.close(fig)

# ---- FIG 3: feature sufficiency ---------------------------------------------
groups = ["DO_history", "DO_plus_other_sensors", "Sensors_plus_ops", "Full"]
glab = {"DO_history": "DO history", "DO_plus_other_sensors": "DO + sensors",
        "Sensors_plus_ops": "Sensors + ops", "Full": "Full (91)"}
arec = {r["Feature group"]: r for r in ablation_df.to_dict("records")}
means = [arec[g]["Pooled OOS RMSE"] for g in groups]
sds = [arec[g]["Fold RMSE SD"] for g in groups]
nfeat = [arec[g]["n_features"] for g in groups]
fig, ax = plt.subplots(figsize=(9.0, 4.9))
xx = np.arange(len(groups))
cols = [GREEN if g == "DO_history" else "#b9c4cc" for g in groups]
ax.bar(xx, means, 0.62, yerr=sds, color=cols, edgecolor="white",
       error_kw=dict(ecolor="#5a5a5a", capsize=5, lw=1.1), zorder=3)
ax.axhline(means[0], color=GREEN, ls=(0, (3, 3)), lw=1.2, zorder=2,
           label="Six recent-DO features")
lab_y = max(m + s for m, s in zip(means, sds)) + 0.075
for xi, (m, nf) in enumerate(zip(means, nfeat)):
    ax.text(xi, lab_y, f"{m:.3f}", ha="center", fontsize=9.4, color="#333", fontweight="bold")
    ax.text(xi, 0.06, f"{nf} feat.", ha="center", fontsize=9.0, color="white", fontweight="bold")
ax.set_xticks(xx); ax.set_xticklabels([glab[g] for g in groups])
ax.set_ylabel("Pooled OOS RMSE (mg/L)")
ax.set_title("Random-forest feature sufficiency", loc="left", pad=8)
ax.set_ylim(0, 1.42)
ax.legend(loc="upper right", borderaxespad=0.6, fontsize=10.0)   # UP in top-right band
despine(ax); ax.grid(axis="x", visible=False)
fig.savefig(FIGDIR / "fig3_feature_sufficiency.png"); plt.close(fig)

# ---- FIG 4: regime-aware uncertainty (reliability + coverage by state) ------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 4.7))
nom = [80, 90, 95]
pooled = [r["Observed %"] for r in calibration_overall.to_dict("records")]
trans = [r["Observed %"] for r in transition_df.to_dict("records")]
axL.plot([78, 97], [78, 97], ls=(0, (4, 3)), color=DIAG, lw=1.4, label="Ideal (nominal)")
axL.plot(nom, pooled, "-o", color=SEA, lw=2.3, ms=8, label="In-regime (pooled Stream C)")
axL.plot(nom, trans, "-s", color=RED, lw=2.3, ms=8, label="Cross-regime (pre to monsoon)")
axL.set_xlabel("Nominal coverage (%)"); axL.set_ylabel("Observed coverage (%)")
axL.set_title("(a)  Interval reliability", loc="left", pad=8)
axL.set_xlim(78, 97); axL.set_ylim(45, 103)
# legend UP in the empty upper-left triangle
axL.legend(loc="upper left", borderaxespad=0.5, fontsize=10.0, handlelength=1.9)
despine(axL)

by = [r for r in multi_state_cov_df.to_dict("records") if r["level"] == 90]
order_s = ["Stable (>=4.5)", "Attention (3.8-4.5)", "Low (<3.8)"]
labels_s = ["Stable\n(>= 4.5)", "Attention\n(3.8 to 4.5)", "Low\n(< 3.8)"]
cov = [next(r["coverage"] for r in by if r["OriginState"] == s) for s in order_s]
cols = [RED if c < 80 else GREEN for c in cov]
xb = np.arange(3)
axR.bar(xb, cov, 0.62, color=cols, edgecolor="white", zorder=3)
axR.axhline(90, color=DIAG, ls=(0, (4, 3)), lw=1.4, label="90% nominal")
for xi, c in zip(xb, cov):
    axR.text(xi, c + 0.9, f"{c:.1f}%", ha="center", fontsize=9.6, color="#333")
axR.set_xticks(xb); axR.set_xticklabels(labels_s)
axR.set_ylabel("Observed coverage at 90% (%)")
axR.set_title("(b)  Coverage by forecast-origin state", loc="left", pad=8)
axR.set_ylim(60, 103)
# legend UP in the top band above the (short) Stable bar
axR.legend(loc="upper left", borderaxespad=0.5, fontsize=10.0)
despine(axR); axR.grid(axis="x", visible=False)
fig.subplots_adjust(wspace=0.26)
fig.savefig(FIGDIR / "fig4_uncertainty.png"); plt.close(fig)

print("\nFigures written to", FIGDIR.resolve())


# =============================================================================
# 12. WRITE SUMMARY JSON
# =============================================================================
summary = {
    "do_lag1_acf": round(do_lag1_acf, 3),
    "stream_P_RMSE": {m: round(rmse(pooled_y, pooled_preds[m]), 3) for m in model_names},
    "stream_P_MAE": {m: round(mae(pooled_y, pooled_preds[m]), 3) for m in model_names},
    "stream_P_R2": {m: round(r2(pooled_y, pooled_preds[m]), 3) for m in model_names},
    "DM_vs_persistence": stats_df.round(4).to_dict("records"),
    "feature_ablation": ablation_df.round(4).to_dict("records"),
    "origin_state_regime": state_df.round(4).to_dict("records"),
    "stream_C_calibration_overall": calibration_overall.round(3).to_dict("records"),
    "stream_C_calibration_by_origin_state": multi_state_cov_df.round(3).to_dict("records"),
    "transfer": {"summary": transition_summary, "calibration": transition_df.round(3).to_dict("records")},
    "stress_test": stress_df.round(3).to_dict("records"),
    "stress_test_uq": stress_uq_df.round(3).to_dict("records"),
    "cusum": cusum_summary,
    "surrogate": {"teacher_kb": round(teacher_kb, 3), "surrogate_kb": round(surrogate_kb, 3),
                  "size_ratio": round(teacher_kb / max(surrogate_kb, 1e-9), 1)},
}
with open(OUT / "AquaSentinel_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
model_summary.to_csv(OUT / "table1_stream_p.csv", index=False)
ablation_df.to_csv(OUT / "table_feature_sufficiency.csv", index=False)
print("Summary and tables written to", OUT.resolve())
