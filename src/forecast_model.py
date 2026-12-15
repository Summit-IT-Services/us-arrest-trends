"""Forecast arrest rates by race to 2030 with a pooled model, tested on past years against simple rules.

The first forecast (race_analysis.py) fitted each national series on its own, and "next year looks like
this year" beat a trend line and a damped-trend model. This script tries to beat that rule by learning from
every state at once: about 50 states x 5 groups x 4 offense types, so the model sees thousands of past
five-year stretches instead of 26 points.

Input : data/processed/metrics.parquet
Output: reports/forecast/{backtest.csv, backtest_by_group.csv, forecast_2030.csv, importance.csv, summary.json}

Series
  groups: white, black, api (all states), ai (American Indian: aian code outside Alaska), an (Alaska Native:
  aian code in Alaska); Hispanic starts in 2017, too short to test.
  offense types: all offenses, violent crime, property crime, drug offenses.
  state series: a state-year counts when agencies reporting all year cover >= 60% of residents and race is
  recorded for >= 90% of arrests, with at least 20 arrests of the group; national series sum every state's
  reporting agencies, as the dashboard does.

What is predicted
  the change in the log rate from the origin year t to t+h, h = 1..5, from what is known in year t only:
  recent changes (1, 3 and 5 years), distance from the group's 5-year average, distance from the national
  rate, the gap to the white rate in the same place, national and all-race momentum, group size, noise.

Test
  rolling origin, as before: standing in each year 2010..2024, train only on stretches that had ended by
  then, forecast 1-5 years ahead, compare with what happened. Error = |forecast / actual - 1| (MAPE).
  Intervals: 10th-90th percentile of the chosen model's backtest errors per horizon; their real coverage
  is checked on the later origins (2018-2024) with quantiles taken from the earlier ones (2010-2017).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "forecast"
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["ALL", "Violent crime", "Property crime", "Drug offenses"]
GROUPS = {"white": "White", "black": "Black", "ai": "American Indian", "an": "Alaska Native", "api": "Asian or Pacific Islander"}
COL = {"white": "white", "black": "black", "ai": "aian", "an": "aian", "api": "api"}
H, Y0, Y1 = 5, 2000, 2025
ORIGINS = range(2010, 2025)
MIN_ARRESTS = 20

m = pd.read_parquet(P / "metrics.parquet")
m = m[m.key.isin(KEYS) & m.level.isin(["all", "group"])]
st = m[m.state != "US"].copy()
sc = st.arrests / st.race_known


# ---------- series: log rate by (geo, group, key) over years, NaN where the data is too thin
def nat(d):
    """National-style series: sum the reporting agencies of every state in d, as the dashboard does."""
    d = d.assign(**{f"n_{c}": d[c] * d.arrests / d.race_known for c in ["white", "black", "aian", "api"]})
    g = d.groupby(["key", "year"])[[f"n_{c}" for c in ["white", "black", "aian", "api"]] + [f"cpop_{c}" for c in ["white", "black", "aian", "api"]] + ["arrests", "pop_full_year"]].sum()
    return g


series = {}  # (geo, group, key) -> pd.Series of log rate indexed by year
pops = {}    # (geo, group, key) -> pd.Series of covered population
for geo_name, d, groups in (("US", st, ["white", "black", "api"]), ("US", st[st.state != "AK"], ["ai"]), ("US", st[st.state == "AK"], ["an"])):
    g = nat(d)
    for grp in groups:
        c = COL[grp]
        for key in KEYS:
            x = g.loc[key]
            r = (x[f"n_{c}"] / x[f"cpop_{c}"] * 1e5).reindex(range(Y0, Y1 + 1))
            series[(geo_name, grp, key)] = np.log(r.where(r > 0))
            pops[(geo_name, grp, key)] = x[f"cpop_{c}"].reindex(range(Y0, Y1 + 1))
    if groups == ["white", "black", "api"]:
        for key in KEYS:  # all-race national rate, for momentum
            x = g.loc[key]
            series[("US", "all", key)] = np.log((x.arrests / x.pop_full_year * 1e5).reindex(range(Y0, Y1 + 1)))

ok = st.cov_ok & st.race_ok
for s_, d in st.groupby("state"):
    d = d.set_index(["key", "year"]).sort_index()
    for key in KEYS:
        if key not in d.index.get_level_values(0):
            continue
        x = d.loc[key].reindex(range(Y0, Y1 + 1))
        good = (x.cov_ok & x.race_ok).fillna(False).astype(bool)
        series[(s_, "all", key)] = np.log((x.arrests / x.pop_full_year * 1e5).where(x.cov_ok.fillna(False).astype(bool) & (x.arrests > 0)))
        for grp in (["an"] if s_ == "AK" else ["white", "black", "ai", "api"]):
            c = COL[grp]
            n = x[c] * x.arrests / x.race_known
            r = n / x[f"cpop_{c}"] * 1e5
            keep = good & (n >= MIN_ARRESTS) & (r > 0)
            series[(s_, grp, key)] = np.log(r.where(keep))
            pops[(s_, grp, key)] = x[f"cpop_{c}"]
        if s_ == "AK":  # Alaska's white rate is the comparison for Alaska Natives
            n = x.white * x.arrests / x.race_known
            r = n / x.cpop_white * 1e5
            series[(s_, "white", key)] = np.log(r.where(good & (n >= MIN_ARRESTS) & (r > 0)))
            pops[(s_, "white", key)] = x.cpop_white


# ---------- features known at origin t, and targets log r(t+h) - log r(t)
def window(s, t, k):
    v = s.reindex(range(t - k, t + 1)).values
    return v


def feats(geo_name, grp, key, t):
    s = series[(geo_name, grp, key)]
    v = window(s, t, 5)  # t-5 .. t
    if np.isnan(v[-1]) or np.isnan(v[-2]) or np.isnan(v[-4]):
        return None
    natg = "ai" if grp == "ai" else ("an" if grp == "an" else grp)
    nat_s = series[("US", natg, key)]
    nv = window(nat_s, t, 3)
    tot = series.get((geo_name, "all", key))
    tv = window(tot, t, 1) if tot is not None else np.array([np.nan, np.nan])
    wh = series.get((geo_name, "white", key))
    d1 = np.diff(v)
    f = {
        "d1": v[-1] - v[-2],
        "d1_prev": v[-2] - v[-3] if not np.isnan(v[-3]) else np.nan,
        "d3": (v[-1] - v[-4]) / 3,
        "d5": (v[-1] - v[0]) / 5 if not np.isnan(v[0]) else np.nan,
        "dev5": v[-1] - np.nanmean(v[1:]),
        "noise": np.nanstd(d1) if np.sum(~np.isnan(d1)) >= 3 else np.nan,
        "rel_nat": v[-1] - nv[-1],
        "nat_d1": nv[-1] - nv[-2],
        "nat_d3": (nv[-1] - nv[0]) / 3,
        "tot_d1": tv[-1] - tv[-2],
        "gap_white": (v[-1] - wh.get(t, np.nan)) if (wh is not None and grp != "white") else 0.0,
        "log_pop": np.log(max(pops[(geo_name, grp, key)].get(t, np.nan), 1)),
        "level": v[-1],
        "is_nat": float(geo_name == "US"),
    }
    for g_ in GROUPS:
        f[f"g_{g_}"] = float(grp == g_)
    for k_ in KEYS:
        f[f"k_{k_}"] = float(key == k_)
    return f


rows = []
for (geo_name, grp, key), s in series.items():
    if grp == "all":
        continue
    for t in range(Y0 + 5, Y1 + 1):
        f = feats(geo_name, grp, key, t)
        if f is None:
            continue
        for h in range(1, H + 1):
            y = s.get(t + h, np.nan) - s[t] if t + h <= Y1 else np.nan
            rows.append({"geo": geo_name, "grp": grp, "key": key, "t": t, "h": h, "y": y, "w": np.sqrt(max(pops[(geo_name, grp, key)].get(t, 0), 1)), **f})
D = pd.DataFrame(rows)
FEATS = [c for c in D.columns if c not in ("geo", "grp", "key", "t", "h", "y", "w")] + ["h"]
print(f"{len(D):,} origin-horizon rows from {D.groupby(['geo', 'grp', 'key']).ngroups:,} series ({(D.geo != 'US').mean():.0%} from states)")


# ---------- models
def m_gbm():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def m_lin():
    return make_pipeline(StandardScaler(), HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=500))


HALF_LIFE = 3.0  # years: how fast older stretches lose weight in the recent-weighted model


def fit_predict(model_fn, train, test, recent=False):
    tr = train.dropna(subset=["y"])
    X, Xt = tr[FEATS].fillna(0), test[FEATS].fillna(0)
    mdl = model_fn()
    if isinstance(mdl, HistGradientBoostingRegressor):
        w = tr.w
        if recent:  # a stretch that ended k years before the origin counts 0.5^(k / HALF_LIFE)
            w = tr.w * 0.5 ** (((tr.t + tr.h).max() - (tr.t + tr.h)) / HALF_LIFE)
        mdl.fit(tr[FEATS], tr.y, sample_weight=w)
        return mdl.predict(test[FEATS]), mdl
    mdl.fit(X, tr.y, huberregressor__sample_weight=tr.w.values)
    return mdl.predict(Xt), mdl


def ets_change(s, t, h):
    v = s[s.index <= t].dropna().values
    try:
        r = ETSModel(v, error="add", trend="add", damped_trend=True).fit(disp=False)
        return float(r.forecast(h)[-1] - v[-1])
    except Exception:
        return 0.0


# ---------- rolling-origin backtest on the national series (what the dashboard shows) and on states
NAT = D[(D.geo == "US")]
res = []
for o in ORIGINS:
    train = D[(D.t + D.h <= o)]
    test = D[(D.t == o) & D.y.notna()]
    if test.empty:
        continue
    pg, _ = fit_predict(m_gbm, train, test)
    pr, _ = fit_predict(m_gbm, train, test, recent=True)
    pl, _ = fit_predict(m_lin, train, test)
    out = test[["geo", "grp", "key", "t", "h", "y"]].copy()
    out["same as last year"] = 0.0
    out["recent trend"] = test.d5.fillna(test.d3).values * test.h.values  # 5-year average change, carried forward
    out["pooled linear"] = pl
    out["pooled boosted trees"] = pg
    out["boosted, recent years weighted"] = pr
    out["blend: half same-as-last-year, half boosted"] = pg / 2
    nat_rows = out.geo == "US"
    out.loc[nat_rows, "damped trend (ETS)"] = [ets_change(series[("US", r.grp, r.key)], r.t, r.h) for r in out[nat_rows].itertuples()]
    res.append(out)
    print(f"origin {o}: {len(test):,} test rows")
R = pd.concat(res, ignore_index=True)
R.to_csv(OUT / "backtest_predictions.csv.gz", index=False)
MODELS = ["same as last year", "recent trend", "damped trend (ETS)", "pooled linear", "pooled boosted trees", "boosted, recent years weighted", "blend: half same-as-last-year, half boosted"]


def ape(pred, y):
    return np.abs(np.exp(pred - y) - 1)


bt = []
for scope, sub in (("national", R[R.geo == "US"]), ("state", R[R.geo != "US"])):
    for mo in MODELS:
        if sub[mo].isna().all():
            continue
        e = ape(sub[mo], sub.y)
        for h in range(1, H + 1):
            bt.append({"scope": scope, "model": mo, "horizon": h, "mape": float(e[sub.h == h].mean()), "n": int((sub.h == h).sum())})
        bt.append({"scope": scope, "model": mo, "horizon": "all", "mape": float(e.mean()), "n": int(len(sub))})
BT = pd.DataFrame(bt)
BT.to_csv(OUT / "backtest.csv", index=False)
nat_all = BT[(BT.scope == "national") & (BT.horizon == "all")].set_index("model").mape.sort_values()
st_all = BT[(BT.scope == "state") & (BT.horizon == "all")].set_index("model").mape.sort_values()
print("\nnational series, mean error over horizons 1-5:\n", nat_all.round(3).to_string())
print("\nstate series:\n", st_all.round(3).to_string())

# by group and by period (does any model beat the rule outside the 2020 shock?)
RN = R[R.geo == "US"].copy()
RN["target_year"] = RN.t + RN.h
grp_tab = []
for mo in MODELS:
    e = ape(RN[mo], RN.y)
    for g_, idx in RN.groupby("grp").groups.items():
        grp_tab.append({"model": mo, "group": g_, "mape": float(e[idx].mean())})
    for name, mask in (("targets before 2020", RN.target_year < 2020), ("targets 2020-2021", RN.target_year.isin([2020, 2021])), ("targets 2022-2025", RN.target_year >= 2022)):
        grp_tab.append({"model": mo, "group": name, "mape": float(e[mask].mean())})
GT = pd.DataFrame(grp_tab).pivot(index="model", columns="group", values="mape").loc[MODELS]
GT.to_csv(OUT / "backtest_by_group.csv")
print("\n", GT.round(3).to_string())

# bias: mean signed error (forecast / actual - 1) by target period; a model that keeps predicting the old
# decline shows up as a negative bias in recent years
bias = pd.DataFrame({mo: RN.assign(e=np.exp(RN[mo] - RN.y) - 1).groupby(pd.cut(RN.target_year, [2010, 2019, 2021, 2025], labels=["2011-2019", "2020-2021", "2022-2025"]), observed=True).e.mean() for mo in MODELS}).T
bias.to_csv(OUT / "backtest_bias.csv")
print("\nbias (forecast/actual - 1) by target years:\n", bias.round(3).to_string())

# is the gain over "same as last year" real? block bootstrap over origins (series within an origin are correlated)
rng = np.random.default_rng(0)
boot = {}
for mo in MODELS[3:]:
    d_o = RN.assign(d=ape(RN[mo], RN.y) - ape(RN["same as last year"], RN.y)).groupby("t").d.mean()
    b = [rng.choice(d_o.values, len(d_o)).mean() for _ in range(5000)]
    boot[mo] = {"diff": float(d_o.mean()), "lo95": float(np.quantile(b, 0.025)), "hi95": float(np.quantile(b, 0.975))}
print("\nerror minus same-as-last-year, national, 95% bootstrap over origins:", {k: {a: round(v, 4) for a, v in d.items()} for k, d in boot.items()})

# ---------- choose: a model replaces "same as last year" only if it beats it clearly on the national series
# (bootstrap 95% range of the gain entirely below zero) and also beats it on the state series
clear = [mo for mo, b in boot.items() if b["hi95"] < 0 and st_all.get(mo, 9) < st_all["same as last year"]]
best = min(clear, key=lambda mo: nat_all[mo]) if clear else "same as last year"
print("\nchosen:", best)

# intervals: quantiles of the chosen model's national log errors per horizon; check coverage out of sample
err = (RN[best] - RN.y)
q = {h: (float(np.quantile(err[RN.h == h], 0.1)), float(np.quantile(err[RN.h == h], 0.9))) for h in range(1, H + 1)}
early, late = RN.t <= 2017, RN.t >= 2018
cov = []
for h in range(1, H + 1):
    eh = err[early & (RN.h == h)]
    lo, hi = np.quantile(eh, 0.1), np.quantile(eh, 0.9)
    el = err[late & (RN.h == h)]
    if len(el):
        cov.append({"horizon": h, "covered": float(((el >= lo) & (el <= hi)).mean()), "n": int(len(el))})
print("80% band, real coverage on 2018-2024 origins:", [(c["horizon"], round(c["covered"], 2)) for c in cov])

# ---------- final forecasts from 2025 with models trained on everything known by 2025
train = D[D.t + D.h <= Y1]
test = D[(D.geo == "US") & (D.t == Y1)].copy()
pg, gbm = fit_predict(m_gbm, train, test)
pr, _ = fit_predict(m_gbm, train, test, recent=True)
pl, _ = fit_predict(m_lin, train, test)
pred = {"same as last year": np.zeros(len(test)), "pooled boosted trees": pg, "pooled linear": pl, "boosted, recent years weighted": pr,
        "blend: half same-as-last-year, half boosted": pg / 2,
        "recent trend": test.d5.fillna(test.d3).values * test.h.values}
if best == "damped trend (ETS)":
    pred[best] = np.array([ets_change(series[("US", r.grp, r.key)], r.t, r.h) for r in test.itertuples()])
FC = []
for i, r in enumerate(test.itertuples()):
    base = series[("US", r.grp, r.key)][Y1]
    p = pred[best][i]
    FC.append({"group": r.grp, "label": GROUPS[r.grp], "key": r.key, "year": Y1 + r.h,
               "forecast": float(np.exp(base + p)), "lo": float(np.exp(base + p - q[r.h][1])), "hi": float(np.exp(base + p - q[r.h][0])),
               "same_as_last_year": float(np.exp(base)), "boosted": float(np.exp(base + pg[i])), "boosted_recent": float(np.exp(base + pr[i]))})
for (geo_name, grp, key), s in series.items():
    if geo_name == "US" and grp in GROUPS:
        for y, v in s.dropna().items():
            FC.append({"group": grp, "label": GROUPS[grp], "key": key, "year": int(y), "actual": float(np.exp(v))})
pd.DataFrame(FC).to_csv(OUT / "forecast_2030.csv", index=False)

# what the boosted model leans on (permutation importance on the last backtest years)
from sklearn.inspection import permutation_importance
tr = D[(D.t + D.h <= 2019)].dropna(subset=["y"])
te = D[(D.t >= 2015) & (D.t + D.h > 2019) & D.y.notna()]
mdl = m_gbm().fit(tr[FEATS], tr.y, sample_weight=tr.w)
pi = permutation_importance(mdl, te[FEATS], te.y, n_repeats=5, random_state=0, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
imp.to_csv(OUT / "importance.csv", header=["mae_increase"])
print("\ntop features:", imp.head(8).round(4).to_dict())

summary = {"rows": int(len(D)), "series": int(D.groupby(["geo", "grp", "key"]).ngroups), "origins": [min(ORIGINS), max(ORIGINS)],
           "national_mape": nat_all.round(4).to_dict(), "state_mape": st_all.round(4).to_dict(), "chosen": best,
           "by_group": GT.round(4).to_dict(), "bias": bias.round(4).to_dict(), "bootstrap_vs_naive": boot, "interval_q": q, "coverage_2018_2024": cov}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print("\nwrote", OUT)
