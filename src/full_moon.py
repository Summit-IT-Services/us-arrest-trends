"""Does the full moon change arrests or crime? Daily counts from New York, Los Angeles and Chicago against the moon.

Input : data/raw/cities/*.json (daily counts from each city's open-data portal, see collect_daily_cities.py)
Output: reports/moon/summary.json, reports/moon/lunar_day_profile.csv, reports/dashboard/moon.js

Method
  * Full-moon times from the ephem astronomy library, converted to each city's local date.
  * Full-moon window = the local calendar day of the full moon and the days either side (3 days).
  * Model per series: quasi-Poisson regression of the daily count on the full-moon window, with fixed
    effects for day of week, each calendar month (year x month) and public holidays; standard errors
    allow for correlation between nearby days (HAC, 7 lags).
  * Also: moon illumination (0 = new, 1 = full) as a continuous measure.
  * Randomization test: in every lunar month a 3-day window is placed at random, 1,000 times; the p-value
    is the share of random placements that give an effect at least as large as the real full-moon window.
  * The last 30 days of each series are dropped because recent records are still being added.
"""
import json
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import ephem
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pandas.tseries.holiday import USFederalHolidayCalendar

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cities"
OUT = ROOT / "reports" / "moon"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261215)


def rows(name):
    return pd.DataFrame(json.loads((RAW / f"{name}.json").read_text(encoding="utf-8"))["rows"])


def daily(df, cat_col=None, keep=None):
    d = df.assign(day=pd.to_datetime(df.day.str[:10]), n=df.n.astype(int))
    if cat_col and keep is not None:
        d = d[d[cat_col].isin(keep)]
    return d.groupby("day").n.sum()


nyc = pd.concat([rows("nyc_hist_by_day_cat"), rows("nyc_ytd_by_day_cat")])
la = pd.concat([rows("la_2010_2019_by_day"), rows("la_2020_on_by_day")])
chi = rows("chi_crimes_by_day_arrest")
chi["arrest"] = chi.arrest.astype(str).str.lower() == "true"
SERIES = [  # key, city, label, time zone, series
    ("nyc_all", "New York", "All arrests", "America/New_York", daily(nyc)),
    ("nyc_fel", "New York", "Felony arrests", "America/New_York", daily(nyc, "law_cat_cd", ["F"])),
    ("nyc_mis", "New York", "Misdemeanor arrests", "America/New_York", daily(nyc, "law_cat_cd", ["M"])),
    ("la_all", "Los Angeles", "All arrests", "America/Los_Angeles", daily(la)),
    ("chi_crime", "Chicago", "Crimes reported", "America/Chicago", daily(chi)),
    ("chi_arrest", "Chicago", "Crimes ending in an arrest", "America/Chicago", daily(chi[chi.arrest])),
]

# ---------- the moon
start, end = datetime(2000, 12, 1), datetime(2027, 1, 31)
fulls, news = [], []
d = ephem.Date(start)
while True:
    d = ephem.next_full_moon(d)
    if d.datetime() > end: break
    fulls.append(d.datetime().replace(tzinfo=timezone.utc))
d = ephem.Date(start)
while True:
    d = ephem.next_new_moon(d)
    if d.datetime() > end: break
    news.append(d.datetime().replace(tzinfo=timezone.utc))
days = pd.date_range("2001-01-01", "2026-12-31")
moon = ephem.Moon()
illum = []
for dd in days:  # illumination at about local midnight in US time zones (05:00 UTC next day)
    moon.compute(ephem.Date(dd.to_pydatetime() + timedelta(hours=29)))
    illum.append(moon.phase / 100)
ILLUM = pd.Series(illum, index=days)
NEWS = pd.Series(news)

hol = USFederalHolidayCalendar().holidays("2001-01-01", "2026-12-31")
extra = [pd.Timestamp(f"{y}-{md}") for y in range(2001, 2027) for md in ("12-24", "12-31", "10-31", "07-04", "01-01")]
HOL = set(hol) | set(extra)


def frame(s, tz):
    s = s[(s.index >= "2001-01-01")].sort_index()
    s = s[s.index <= s.index.max() - pd.Timedelta(days=30)]
    s = s.reindex(pd.date_range(s.index.min(), s.index.max()), fill_value=0)
    f = pd.DataFrame({"n": s})
    z = ZoneInfo(tz)
    full_local = pd.DatetimeIndex([pd.Timestamp(x.astimezone(z).date()) for x in fulls])
    dist = np.min(np.abs((f.index.values[:, None] - full_local.values[None, :]).astype("timedelta64[D]").astype(int)), axis=1)
    f["dist"] = dist
    f["full0"] = (dist == 0).astype(int)
    f["full"] = (dist <= 1).astype(int)
    f["illum"] = ILLUM.reindex(f.index).values
    new_local = pd.DatetimeIndex([pd.Timestamp(x.astimezone(z).date()) for x in news])
    idx = np.searchsorted(new_local.values, f.index.values, side="right") - 1
    f["lunar_day"] = ((f.index.values - new_local.values[idx]).astype("timedelta64[D]").astype(int)).clip(0, 29)
    f["dow"] = f.index.dayofweek
    f["ym"] = f.index.strftime("%Y-%m")
    f["hol"] = f.index.isin(HOL).astype(int)
    f = f[f.n > 0]  # days with no records are gaps in the data, not days without arrests
    return f


def fit(f, term):
    m = smf.glm(f"n ~ {term} + C(dow) + C(ym) + hol", f, family=sm.families.Poisson())
    r = m.fit(scale="X2", cov_type="HAC", cov_kwds={"maxlags": 7})
    b, se = r.params[term], r.bse[term]
    return {"irr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)), "hi": float(np.exp(b + 1.96 * se)), "p": float(r.pvalues[term])}, r


results, profile = [], []
for key, city, label, tz, s in SERIES:
    f = frame(s, tz)
    full, base = fit(f, "full")
    il, _ = fit(f, "illum")
    f0, _ = fit(f, "full0")
    # permutation: effect of the full-moon window on the ratio of actual to expected (model without the moon)
    b0 = smf.glm("n ~ C(dow) + C(ym) + hol", f, family=sm.families.Poisson()).fit(scale="X2")
    ratio = (f.n / b0.fittedvalues).values
    dist = f.dist.values
    obs = ratio[dist <= 1].mean() / ratio[dist > 1].mean() - 1
    # null: one 3-day window placed at random inside every lunar month, 1,000 times
    cyc = np.cumsum(np.r_[1, np.diff(f.lunar_day.values) < 0])
    ld = f.lunar_day.values
    perm = []
    for _ in range(1000):
        off = rng.integers(0, 27, size=cyc.max() + 1)[cyc]
        fm = (ld >= off) & (ld <= off + 2)
        perm.append(ratio[fm].mean() / ratio[~fm].mean() - 1)
    perm = np.array(perm)
    p_perm = float((np.abs(perm) >= abs(obs)).mean())
    prof = pd.DataFrame({"lunar_day": f.lunar_day, "ratio": ratio}).groupby("lunar_day").ratio.agg(["mean", "std", "count"])
    for ld, r in prof.iterrows():
        profile.append({"series": key, "lunar_day": int(ld), "pct": float(r["mean"] - 1),
                        "lo": float(r["mean"] - 1 - 1.96 * r["std"] / np.sqrt(r["count"])), "hi": float(r["mean"] - 1 + 1.96 * r["std"] / np.sqrt(r["count"]))})
    results.append({"key": key, "city": city, "label": label, "first": str(f.index.min().date()), "last": str(f.index.max().date()),
                    "days": int(len(f)), "events": int(f.n.sum()), "full_days": int(f.full.sum()), "full_moons": int(f.full0.sum()),
                    "full": full, "full_day_only": f0, "illum": il, "perm_effect": float(obs), "perm_p": p_perm,
                    "perm_q95": float(np.quantile(np.abs(perm), 0.95))})
    print(f"{city:12s} {label:28s} {f.n.sum():>11,} events  full-moon window {100 * (full['irr'] - 1):+.2f}% "
          f"[{100 * (full['lo'] - 1):+.2f}, {100 * (full['hi'] - 1):+.2f}] p={full['p']:.3f}  perm p={p_perm:.3f}  "
          f"illum {100 * (il['irr'] - 1):+.2f}% p={il['p']:.3f}")

prof = pd.DataFrame(profile)
prof.to_csv(OUT / "lunar_day_profile.csv", index=False)
n_tests = len(results) * 2
summary = {"results": results, "tests": n_tests, "bonferroni_alpha": 0.05 / n_tests,
           "events": int(sum(r["events"] for r in results if r["key"] in ("nyc_all", "la_all", "chi_crime")))}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
js = {"results": results, "profile": prof.round(5).to_dict("records"), "tests": n_tests, "events": summary["events"]}
(ROOT / "reports" / "dashboard" / "moon.js").write_text("window.MOON=" + json.dumps(js, separators=(",", ":")) + ";\n", encoding="utf-8")
