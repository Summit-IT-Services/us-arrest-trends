"""Race analysis: who is arrested for what, tests of common claims, and arrest-rate forecasts to 2030.

Input : data/processed/{metrics,state_year_offense,state_year_drugs,population}.parquet, offenses.csv
Output: reports/race/*.csv, reports/race/summary.json, reports/dashboard/findings.js

Groups
  white, black, api (Asian or Pacific Islander): FBI race codes, all states.
  aian is one FBI code ("American Indian or Alaska Native"); Census estimates also give one group.
  It is split by place: Alaska Native = the code in Alaska, American Indian = the code in the other
  49 states and DC. Each is compared with the white rate in the same place.
  hisp (Hispanic, any race): ethnicity, only from states that recorded it for >= 80% of arrests.

"Today" = 2023-2025 pooled and "then" = 2000-2002 pooled, so small groups are not one-year noise.
Arrests count arrests, not people and not crimes; see docs/METHODOLOGY.md.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "race"
OUT.mkdir(parents=True, exist_ok=True)
RACES = ["white", "black", "aian", "api"]
NOT_IN_TOTAL = {"270", "290"}
NOW, THEN = [2023, 2024, 2025], [2000, 2001, 2002]
NUM = ["arrests", "race_known", "white", "black", "aian", "api", "pop_full_year",
       "cpop_white", "cpop_black", "cpop_aian", "cpop_api", "cpop_hisp"]
ETH = ["hisp", "nonhisp", "eth_known", "arrests", "cpop_hisp", "pop_full_year"]
GROUPS = [  # key, label, geography, FBI column
    ("white", "White", "us", "white"), ("black", "Black", "us", "black"),
    ("ai", "American Indian", "ai", "aian"), ("an", "Alaska Native", "an", "aian"),
    ("api", "Asian or Pacific Islander", "us", "api"), ("hisp", "Hispanic (any race)", "us", "hisp")]
# first full calendar year that adult marijuana possession was legal (public record; verify before citing)
LEGAL = {"CO": 2013, "WA": 2013, "AK": 2016, "OR": 2016, "DC": 2016, "CA": 2017, "MA": 2017, "NV": 2017,
         "ME": 2017, "VT": 2019, "MI": 2019, "IL": 2020, "AZ": 2021, "MT": 2021, "NJ": 2022, "NY": 2022,
         "VA": 2022, "NM": 2022, "CT": 2022, "RI": 2023, "MO": 2023, "MD": 2024, "DE": 2024, "MN": 2024, "OH": 2024}
SERIOUS = ["011", "020", "030", "040", "050", "070"]                          # usually reported by victims
DISCRETION = ["18", "240", "250", "230", "220", "19", "280", "160", "150"]  # usually found by police

m = pd.read_parquet(P / "metrics.parquet")
cat = pd.read_csv(P / "offenses.csv", dtype=str)
NAME = dict(zip(cat.offense, cat.offense_name))
NAME.update({"ALL": "All offenses"})
st = m[m.state != "US"]


def geo(d):
    """Sum states, then turn counts into scaled numerators (n_*) and populations (d_*)."""
    g = d.groupby(["year", "level", "key"])[NUM].sum()
    e = d[d.eth_completeness >= 0.8].groupby(["year", "level", "key"])[ETH].sum().add_suffix("_e")
    g = g.join(e)
    sc = g.arrests / g.race_known
    for r in RACES:
        g[f"n_{r}"], g[f"d_{r}"] = g[r] * sc, g[f"cpop_{r}"]
    se = g.arrests_e / g.eth_known_e
    g["n_hisp"], g["d_hisp"] = g.hisp_e * se, g.cpop_hisp_e
    g["n_nonhisp"], g["d_nonhisp"] = g.nonhisp_e * se, g.pop_full_year_e - g.cpop_hisp_e
    g["n_all"], g["d_all"] = g.arrests, g.pop_full_year
    g["hisp_cover"] = g.cpop_hisp_e / g.cpop_hisp  # share of Hispanic residents in states with ethnicity data
    return g.reset_index()


G = {"us": geo(st), "ai": geo(st[st.state != "AK"]), "an": geo(st[st.state == "AK"])}


def pooled(geo_key, years, col, level=None, key=None):
    g = G[geo_key]
    g = g[g.year.isin(years)]
    if level: g = g[g.level == level]
    if key: g = g[g.key == key]
    s = g.groupby(["level", "key"])[[f"n_{col}", f"d_{col}"]].sum()
    return (s[f"n_{col}"] / s[f"d_{col}"] * 1e5).rename(col)


def rate(geo_key, years, col, key="ALL"):
    lvl = "all" if key == "ALL" else ("group" if key[0].isalpha() else "offense")
    r = pooled(geo_key, years, col, lvl, key)
    return float(r.iloc[0]) if len(r) else np.nan


def white_geo(geo_key):
    return geo_key  # the white rate is always taken in the same place as the group


# ---------- 1. who is arrested for what
offense_keys = [k for k in cat.offense if k not in NOT_IN_TOTAL]
profiles, table = {}, []
for gk, glabel, geok, col in GROUPS:
    g = G[geok]
    off = g[(g.level == "offense") & g.key.isin(offense_keys)]
    for yrs, tag in ((NOW, "now"), (THEN, "then")):
        n = off[off.year.isin(yrs)].groupby("key")[f"n_{col}"].sum()
        if n.sum() <= 0 or (col == "hisp" and tag == "then"):
            continue
        sh = (n / n.sum()).sort_values(ascending=False)
        profiles.setdefault(gk, {})[tag] = [{"key": k, "label": NAME[k], "share": round(float(v), 4)} for k, v in sh.items()]
for k in ["ALL"] + sorted(m[m.level == "group"].key.unique()) + offense_keys:
    row = {"key": k, "label": NAME.get(k, k), "level": "all" if k == "ALL" else ("group" if k[0].isalpha() else "offense")}
    for gk, _, geok, col in GROUPS:
        r = rate(geok, NOW, col, k)
        w = rate(geok, NOW, "white", k)
        row[f"rate_{gk}"] = round(r, 1) if np.isfinite(r) else None
        row[f"ratio_{gk}"] = round(r / w, 2) if np.isfinite(r) and w and np.isfinite(w) and gk != "white" else None
        r0 = rate(geok, THEN, col, k) if gk != "hisp" else np.nan
        w0 = rate(geok, THEN, "white", k)
        row[f"ratio0_{gk}"] = round(r0 / w0, 2) if np.isfinite(r0) and w0 and gk != "white" else None
        row[f"rate0_{gk}"] = round(r0, 1) if np.isfinite(r0) else None
    cand = {gk: row[f"rate_{gk}"] for gk, *_ in GROUPS if row[f"rate_{gk}"] is not None}
    row["highest"] = max(cand, key=cand.get) if cand else None
    row["lowest"] = min(cand, key=cand.get) if cand else None
    table.append(row)
tab = pd.DataFrame(table)
tab.to_csv(OUT / "offense_by_race_2023_2025.csv", index=False)
prof_rows = [{"group": g, "period": t, **x} for g, d in profiles.items() for t, xs in d.items() for x in xs]
pd.DataFrame(prof_rows).to_csv(OUT / "race_offense_profiles.csv", index=False)

# ---------- 2. claims
H = []
T = lambda k: tab.set_index("key").loc[k]
off_tab = tab[tab.level == "offense"]
big = off_tab[off_tab.key.isin([k for k in offense_keys if k not in ("301", "302", "012")])]

# 2a Black rate above white for every offense?
above = big[big.ratio_black > 1]
H.append({"id": "black_all", "claim": "Black Americans are arrested at higher rates than white Americans for every kind of offense.",
          "n_above": int(len(above)), "n": int(len(big)),
          "below": big[big.ratio_black <= 1][["label", "ratio_black"]].to_dict("records"),
          "top": big.sort_values("ratio_black", ascending=False).head(5)[["label", "ratio_black", "rate_black", "rate_white"]].to_dict("records")})

# 2b is the gap mostly drugs? compare group ratios now vs then
grp = tab[tab.level.isin(["group", "all"])].set_index("key")
H.append({"id": "drugs_gap", "claim": "The Black–white arrest gap is mostly a drug-war effect.",
          "ratios_now": grp.ratio_black.round(2).to_dict(), "ratios_then": grp.ratio0_black.round(2).to_dict()})

# 2c marijuana possession ratio (ACLU: 3.73x in 2010, 3.64x in 2018)
d = pd.read_parquet(P / "state_year_drugs.parquet")
d = d[(d.agency_set == "full_year") & (d.drug_activity == "Possession") & (d.drug_type == "Marijuana")]
pops = st[st.level == "all"][["state", "year", "cpop_white", "cpop_black", "cov_ok", "race_ok"]]
mj = d.groupby(["state", "year"])[["arrests", "race_known", "white", "black"]].sum().reset_index().merge(pops, on=["state", "year"])
mj["n_w"], mj["n_b"] = mj.white * mj.arrests / mj.race_known, mj.black * mj.arrests / mj.race_known
mjus = mj.groupby("year")[["n_w", "n_b", "cpop_white", "cpop_black", "arrests"]].sum()
mjus["rate_w"], mjus["rate_b"] = mjus.n_w / mjus.cpop_white * 1e5, mjus.n_b / mjus.cpop_black * 1e5
mjus["ratio"] = mjus.rate_b / mjus.rate_w
mjus.round(3).to_csv(OUT / "marijuana_possession_by_race.csv")
H.append({"id": "marijuana", "claim": "Black people are about 3.6 to 3.7 times as likely as white people to be arrested for marijuana possession (ACLU, 2010 and 2018).",
          "ratio": mjus.ratio.round(2).to_dict(), "rate_b": mjus.rate_b.round(1).to_dict(), "rate_w": mjus.rate_w.round(1).to_dict()})

# 2d legalization: marijuana possession arrests and the ratio, 3 years before vs after, against never-legal states
mj["ok"] = mj.cov_ok & mj.race_ok & (mj.race_known > 0)
mj["rate"] = (mj.n_w + mj.n_b) / (mj.cpop_white + mj.cpop_black) * 1e5
never = [s for s in mj.state.unique() if s not in LEGAL]
rows = []
for s, t in LEGAL.items():
    a = mj[(mj.state == s) & mj.ok].set_index("year")
    pre, post = [t - 3, t - 2, t - 1], [t, t + 1, t + 2]
    if a.index.isin(pre).sum() < 2 or a.index.isin(post).sum() < 2:
        continue
    def win(df, yrs):
        x = df[df.index.isin(yrs)]
        return x.n_b.sum() / x.cpop_black.sum() * 1e5, x.n_w.sum() / x.cpop_white.sum() * 1e5
    bp, wp = win(a, pre); bq, wq = win(a, post)
    c = mj[mj.state.isin(never) & mj.ok].groupby("year")[["n_b", "n_w", "cpop_black", "cpop_white"]].sum()
    cbp, cwp = win(c, pre); cbq, cwq = win(c, post)
    rows.append({"state": s, "legal_year": t, "black_pre": bp, "black_post": bq, "white_pre": wp, "white_post": wq,
                 "ratio_pre": bp / wp, "ratio_post": bq / wq, "ctrl_ratio_pre": cbp / cwp, "ctrl_ratio_post": cbq / cwq,
                 "chg_black": bq / bp - 1, "chg_white": wq / wp - 1, "ctrl_chg_black": cbq / cbp - 1, "ctrl_chg_white": cwq / cwp - 1})
lg = pd.DataFrame(rows)
lg.round(3).to_csv(OUT / "legalization_before_after.csv", index=False)
# two-way fixed effects on state-years with good data (log ratio and log rate)
pan = mj[mj.ok & (mj.n_w > 20) & (mj.n_b > 5)].copy()
pan["legal"] = [int(y >= LEGAL.get(s, 9999)) for s, y in zip(pan.state, pan.year)]
pan["lratio"] = np.log((pan.n_b / pan.cpop_black) / (pan.n_w / pan.cpop_white))
pan["lrate"] = np.log(pan.rate)
fe = {}
for yv in ("lrate", "lratio"):
    r = smf.ols(f"{yv} ~ legal + C(state) + C(year)", pan).fit(cov_type="cluster", cov_kwds={"groups": pan.state.astype("category").cat.codes})
    fe[yv] = {"coef": float(r.params["legal"]), "lo": float(r.conf_int().loc["legal", 0]), "hi": float(r.conf_int().loc["legal", 1]),
              "p": float(r.pvalues["legal"]), "n": int(r.nobs), "states": int(pan.state.nunique())}
H.append({"id": "legalization", "claim": "Legalizing marijuana closed the racial gap in marijuana arrests.",
          "states": int(len(lg)), "median_chg_black": float(lg.chg_black.median()), "median_chg_white": float(lg.chg_white.median()),
          "median_ratio_pre": float(lg.ratio_pre.median()), "median_ratio_post": float(lg.ratio_post.median()),
          "ctrl_ratio_pre": float(lg.ctrl_ratio_pre.median()), "ctrl_ratio_post": float(lg.ctrl_ratio_post.median()), "twfe": fe})

# 2e gap over time
us_all = G["us"][G["us"].level == "all"].set_index("year")
bw = (us_all.n_black / us_all.d_black) / (us_all.n_white / us_all.d_white)
yrs = np.array(bw.index)
slope = stats.linregress(yrs[yrs <= 2019], bw[yrs <= 2019].values)
H.append({"id": "gap_trend", "claim": "The Black–white arrest gap has been shrinking.", "ratio": bw.round(3).to_dict(),
          "slope_2000_2019": float(slope.slope), "p_2000_2019": float(slope.pvalue)})

# 2f discretion: police-found vs victim-reported offenses
def class_ratio(keys, years, col="black", geok="us"):
    g = G[geok]; g = g[(g.level == "offense") & g.key.isin(keys) & g.year.isin(years)]
    s = g[[f"n_{col}", f"d_{col}", "n_white", "d_white", "year", "key"]]
    nb = s[f"n_{col}"].sum(); nw = s.n_white.sum()
    db = s.drop_duplicates("year")[f"d_{col}"].sum(); dw = s.drop_duplicates("year").d_white.sum()
    return (nb / db) / (nw / dw)
H.append({"id": "discretion", "claim": "Racial gaps are widest for offenses where police use the most discretion (drugs, disorderly conduct, vagrancy), not for serious crimes victims report.",
          "serious_now": class_ratio(SERIOUS, NOW), "discretion_now": class_ratio(DISCRETION, NOW),
          "serious_then": class_ratio(SERIOUS, THEN), "discretion_then": class_ratio(DISCRETION, THEN),
          "serious": [{"label": NAME[k], "ratio": T(k).ratio_black} for k in SERIOUS],
          "discretionary": [{"label": NAME[k], "ratio": T(k).ratio_black} for k in DISCRETION]})

# 2g racial threat: states with larger Black populations have larger gaps?
sl = m[(m.level == "all") & (m.state != "US") & m.cov_ok & m.race_ok & (m.pop_black >= 50000)]
thr = {}
for y in (2005, 2015, 2025):
    x = sl[sl.year == y]
    rho = stats.spearmanr(x.popshare_black, x.ratio_black_to_white)
    thr[y] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": int(len(x))}
x25 = sl[sl.year == 2025].sort_values("ratio_black_to_white")
H.append({"id": "threat", "claim": "States with larger Black populations arrest Black residents at a higher rate compared with white residents (the 'racial threat' idea).",
          "spearman": thr, "lowest": x25.head(3)[["state_name", "ratio_black_to_white", "popshare_black"]].to_dict("records"),
          "highest": x25.tail(3)[["state_name", "ratio_black_to_white", "popshare_black"]].to_dict("records")})

# 2h Native groups and alcohol
alc = ["210", "220", "230"]
def share_of(gk, keys):
    xs = profiles[gk]["now"]; return sum(x["share"] for x in xs if x["key"] in keys)
H.append({"id": "native_alcohol", "claim": "Alcohol drives the high arrest rates of American Indians and Alaska Natives.",
          "alc_share": {g: share_of(g, alc) for g in ("white", "black", "ai", "an", "api", "hisp")},
          "ratios": {NAME[k]: {"ai": T(k).ratio_ai, "an": T(k).ratio_an} for k in alc + ["011", "040", "080", "ALL"]},
          "rates_all": {"ai": T("ALL").rate_ai, "an": T("ALL").rate_an, "white_ai_area": rate("ai", NOW, "white"), "white_an_area": rate("an", NOW, "white")}})

# 2i Asian or Pacific Islander lowest
lowest = big[big.lowest == "api"]
H.append({"id": "api_lowest", "claim": "Asian and Pacific Islander Americans have the lowest arrest rates.", "n_lowest": int(len(lowest)), "n": int(len(big)),
          "not_lowest": big[big.lowest != "api"][["label", "lowest", "rate_api", "rate_white"]].to_dict("records"), "ratio_all": T("ALL").ratio_api})

# 2j Hispanic vs non-Hispanic
hisp = {}
for k in ["ALL"] + sorted(m[m.level == "group"].key.unique()):
    hisp[k] = {"hisp": rate("us", NOW, "hisp", k), "nonhisp": rate("us", NOW, "nonhisp", k)}
cover = G["us"][(G["us"].level == "all") & G["us"].year.isin(NOW)].hisp_cover.mean()
H.append({"id": "hispanic", "claim": "Hispanic people are arrested at higher rates than non-Hispanic people.", "rates": hisp, "hisp_cover": float(cover)})

# 2k juveniles vs adults
so = pd.read_parquet(P / "state_year_offense.parquet")
so = so[(so.agency_set == "full_year") & ~so.offense.isin(NOT_IN_TOTAL)]
jv = so.groupby(["state", "year"])[["white_juv", "black_juv", "white_adult", "black_adult"]].sum().reset_index()
pop = pd.read_parquet(P / "population.parquet")
pop = pop[pop.race.isin(["white", "black"])]
w = {"a00_09": 1, "a10_14": 1, "a15_19": 0.6}
pop["juv"] = pop["pop"] * pop.age_band.map(w).fillna(0)
pp = pop.groupby(["state", "year", "race"]).agg(total=("pop", "sum"), juv=("juv", "sum")).reset_index()
pp["adult"] = pp.total - pp.juv
pw = pp.pivot_table(index=["state", "year"], columns="race", values=["juv", "adult"]).reset_index()
pw.columns = ["state", "year"] + [f"{a}_{b}" for a, b in pw.columns[2:]]
cov = st[st.level == "all"][["state", "year", "cov_full_year", "cov_ok", "race_ok"]]
jv = jv.merge(pw, on=["state", "year"]).merge(cov, on=["state", "year"])
jv = jv[jv.cov_ok & jv.race_ok]
k = jv.cov_full_year.clip(upper=1)
juv = {}
for y, x in jv.assign(k=k).groupby("year"):
    jr = (x.black_juv.sum() / (x.juv_black * x.k).sum()) / (x.white_juv.sum() / (x.juv_white * x.k).sum())
    ar = (x.black_adult.sum() / (x.adult_black * x.k).sum()) / (x.white_adult.sum() / (x.adult_white * x.k).sum())
    juv[int(y)] = {"juvenile": round(float(jr), 3), "adult": round(float(ar), 3)}
H.append({"id": "juvenile", "claim": "The Black–white gap is larger among young people than among adults.", "by_year": juv})

# 2l arrests rising?
H.append({"id": "trend", "claim": "Arrests in America are rising.",
          "rate": {y: float(us_all.loc[y, "n_all"] / us_all.loc[y, "d_all"] * 1e5) for y in (2000, 2010, 2019, 2020, 2025)},
          "violent": {y: float(G["us"].query("level=='group' and key=='Violent crime' and year==@y").eval("n_all/d_all*1e5").iloc[0]) for y in (2000, 2019, 2020, 2025)}})

# 2m American Indian rates differ hugely by state (states with >= 10,000 AIAN residents, 2023-2025 pooled)
ns = st[(st.level == "all") & st.year.isin(NOW) & st.cov_ok & st.race_ok]
ns = ns.assign(n_a=ns.aian * ns.arrests / ns.race_known, n_w=ns.white * ns.arrests / ns.race_known)
ns = ns.groupby(["state", "state_name"])[["n_a", "n_w", "cpop_aian", "cpop_white", "pop_aian"]].sum()
ns = ns[ns.pop_aian / len(NOW) >= 10000]
ns["rate_aian"], ns["rate_white"] = ns.n_a / ns.cpop_aian * 1e5, ns.n_w / ns.cpop_white * 1e5
ns["ratio"] = ns.rate_aian / ns.rate_white
ns = ns.sort_values("ratio", ascending=False).reset_index()
ns[["state", "state_name", "rate_aian", "rate_white", "ratio"]].round(2).to_csv(OUT / "aian_by_state_2023_2025.csv", index=False)
# national American Indian rate if only non-Hispanic AIAN residents are counted (police rarely record
# Hispanic people of Indigenous Latin American origin as AIAN, but the Census counts many of them as AIAN)
popn = pd.read_parquet(P / "population.parquet")
nh = popn[(popn.race == "aian") & (popn.hispanic != "hispanic")].groupby(["state", "year"])["pop"].sum().rename("pop_aian_nh").reset_index()
x = st[(st.level == "all") & st.year.isin(NOW) & (st.state != "AK")].merge(nh, on=["state", "year"])
k_ = x.cov_full_year.clip(upper=1)
ai_nh = (x.aian * x.arrests / x.race_known).sum() / (x.pop_aian_nh * k_).sum() * 1e5
ai_nh_ratio = ai_nh / rate("ai", NOW, "white")
H.append({"id": "native_states", "claim": "American Indian arrest rates are close to the white rate everywhere.", "ai_nonhisp_rate": float(ai_nh), "ai_nonhisp_ratio": float(ai_nh_ratio),
          "top": ns.head(6)[["state_name", "ratio", "rate_aian"]].to_dict("records"),
          "bottom": ns.tail(5)[["state_name", "ratio", "rate_aian"]].to_dict("records"), "n": int(len(ns)),
          "n_above2": int((ns.ratio > 2).sum())})

# ---------- 3. forecasts to 2030, checked on past years first
def fc(y, h, model):
    ly = np.log(y.values)
    if model == "same as last year":
        return np.exp(np.repeat(ly[-1], h))
    if model == "recent trend":  # straight line through the last 8 years, on a log scale
        t = np.arange(len(ly))[-8:]; b = np.polyfit(t, ly[-8:], 1)
        return np.exp(np.polyval(b, np.arange(len(ly), len(ly) + h)))
    r = ETSModel(ly, error="add", trend="add", damped_trend=True).fit(disp=False)
    return np.exp(r.forecast(h))
MODELS = ["same as last year", "recent trend", "damped trend (ETS)"]
SER = []
for gk, glabel, geok, col in GROUPS[:-1]:  # Hispanic: 2017+ only, too short to test
    g = G[geok]
    for key in ["ALL", "Violent crime", "Property crime", "Drug offenses"]:
        x = g[(g.key == key)].set_index("year").sort_index()
        s = (x[f"n_{col}"] / x[f"d_{col}"] * 1e5).dropna()
        s = s[s > 0]
        if len(s) == 26:
            SER.append((gk, glabel, key, s))
err = {mo: {h: [] for h in range(1, 6)} for mo in MODELS}
for gk, gl, key, s in SER:
    for o in range(2010, 2025):
        tr = s[s.index <= o]
        for mo in MODELS:
            p = fc(tr, 5, mo)
            for h in range(1, 6):
                if o + h in s.index:
                    err[mo][h].append(float(np.log(p[h - 1] / s[o + h])))
bt = {mo: {h: {"mape": float(np.mean(np.abs(np.exp(np.array(v)) - 1))), "n": len(v)} for h, v in hs.items()} for mo, hs in err.items()}
overall = {mo: float(np.mean([bt[mo][h]["mape"] for h in range(1, 6)])) for mo in MODELS}
best = min(overall, key=overall.get)
q = {h: (float(np.quantile(err[best][h], 0.1)), float(np.quantile(err[best][h], 0.9))) for h in range(1, 6)}
FC = []
for gk, gl, key, s in SER:
    p = fc(s, 5, best)
    for h in range(1, 6):
        FC.append({"group": gk, "label": gl, "key": key, "year": 2025 + h, "forecast": float(p[h - 1]),
                   "lo": float(p[h - 1] / np.exp(q[h][1])), "hi": float(p[h - 1] / np.exp(q[h][0]))})
    for y, v in s.items():
        FC.append({"group": gk, "label": gl, "key": key, "year": int(y), "actual": float(v)})
fcdf = pd.DataFrame(FC)
fcdf.to_csv(OUT / "forecast_by_race.csv", index=False)
pd.DataFrame([{"model": mo, "horizon": h, **v} for mo, hs in bt.items() for h, v in hs.items()]).to_csv(OUT / "forecast_backtest.csv", index=False)

summary = {"claims": H, "backtest": bt, "overall_mape": overall, "best_model": best, "interval_q": q,
           "profiles": profiles, "table": table, "now": NOW, "then": THEN}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else (o.item() if hasattr(o, "item") else str(o))), encoding="utf-8")


def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer): return int(o)
    return o


fjs = {"groups": [{"k": g, "label": l} for g, l, *_ in GROUPS], "profiles": profiles, "table": table,
       "forecast": fcdf.to_dict("records"), "best": best, "overall": overall, "claims": H}
(ROOT / "reports" / "dashboard" / "findings.js").write_text("window.FIND=" + json.dumps(clean(fjs), separators=(",", ":")) + ";\n", encoding="utf-8")
print(json.dumps(clean({"best": best, "overall": overall, "claims": H}), indent=1)[:20000])
