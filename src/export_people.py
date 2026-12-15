"""Arrests by sex x age and by race (or Hispanic origin) x under-18 / 18-and-over, for the dashboard's
People / Sex / Age filters and the arrest pyramid (reports/dashboard/people/).

What the FBI's arrest files can be cut by (the 56 counts per agency, offense and year):
  * sex x single years of age up to 24, then 5-year groups (codes 001-044)
  * race x under 18 / 18 and over (045-052), Hispanic origin x under 18 / 18 and over (053-056)
  They never count race by sex, or race by detailed age, so those combinations cannot be shown.

Output (plain scripts, so the page also works from disk):
  people/<slug>.js : PPL_LOAD(key, {c: {cell: [state x year counts]}, ue: {...}}) for every offense key
  people/pop.js    : PPL_POP({c: {cell: [state x year residents inside the reporting agencies' areas]}, ue: {...}})
Cells: m_<band>, f_<band> for bands u18, 18_24, 25_34, 35_44, 45_54, 55_64, 65 (sex x age, every race);
       white_j, white_a, black_j, ..., api_a (race as police recorded it, j = under 18, a = 18 and over);
       hisp_j, hisp_a, non_j, non_a (Hispanic origin recorded / not Hispanic).
ue = the US figures for Hispanic origin from states that recorded ethnicity for >= 80% of arrests only (as in
metrics.py); per year: hj, ha, nj, na (counts) and jt, at (all arrests under 18 / 18+) in those states.
Residents: Census estimates x coverage k (same k as every other rate). Ages 2010-2025 are single years; the
2000-2009 file only has 5-year groups, so its 15-19 group is split 3/5 under 18, 2/5 aged 18-19.
Every count here adds up to the arrests in state_year_offense.parquet (checked below).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_dataset as bd  # noqa: E402

P = ROOT / "data" / "processed"
RAWC = ROOT / "data" / "raw" / "census"
OUT = ROOT / "reports" / "dashboard" / "people"
NOT_IN_TOTAL = {"270", "290"}
ETH_MIN = 0.80
c = lambda *ix: [f"c{i:03d}" for i in ix]  # noqa: E731
BANDS = {"u18": range(1, 7), "18_24": range(7, 14), "25_34": (14, 15), "35_44": (16, 17), "45_54": (18, 19),
         "55_64": (20, 21), "65": (22,)}
CELLS = {}
for b, ix in BANDS.items():
    CELLS[f"m_{b}"] = c(*ix)
    CELLS[f"f_{b}"] = c(*[i + 22 for i in ix])
for j, r in enumerate(("white", "black", "aian", "api")):
    CELLS[f"{r}_a"], CELLS[f"{r}_j"] = c(45 + j), c(49 + j)
CELLS.update({"hisp_a": c(53), "non_a": c(54), "hisp_j": c(55), "non_j": c(56)})
SEXAGE = [k for k in CELLS if k[:2] in ("m_", "f_")]


def slug(k):
    return re.sub(r"[^a-z0-9]+", "-", k.lower()).strip("-")


def arrest_cells():
    """Same agencies and offense totals as build_dataset.build_arrests (full-year reporters only)."""
    top = [o[0] for o in bd.OFFENSES]
    out = []
    for y in bd.YEARS:
        ag = pd.read_parquet(bd.INT / f"agency_{y}.parquet")
        ag["state"] = ag["state_code"].map(bd.STATE_NUM)
        ag = ag[ag["state"].notna() & (ag["months_reported"] == 12)]
        d = pd.read_parquet(bd.INT / f"asr_agency_{y}.parquet")
        d["offense"] = d["offense"].replace(bd.RECODE_2015)
        d = d[d["ori"].isin(ag["ori"])]
        drug, _ = bd.pick_total(d, bd.DRUG_CANDIDATES, "18")
        gamb, _ = bd.pick_total(d, bd.GAMBLING_CANDIDATES, "19")
        pros, _ = bd.pick_total(d, bd.PROSTITUTION_CANDIDATES, "160")
        main = pd.concat([d[d.offense.isin(set(top) - {"18", "19", "160"})], drug, gamb, pros], ignore_index=True)
        main = main.join(ag.set_index("ori")["state"], on="ori")
        m = pd.DataFrame({k: main[cols].sum(axis=1) for k, cols in CELLS.items()})
        m[["year", "state", "offense"]] = main[["year", "state", "offense"]]
        out.append(m.groupby(["year", "state", "offense"], as_index=False).sum())
        print(y, end=" ", flush=True)
    print()
    return pd.concat(out, ignore_index=True)


def census_cells():
    """state x year residents for every cell (race alone, any origin; AIAN non-Hispanic only, as in metrics.py)."""
    def band1(age):
        if age < 18: return "u18"
        if age < 25: return "18_24"
        if age >= 65: return "65"
        lo = (age - 5) // 10 * 10 + 5
        return f"{lo}_{lo + 9}"
    rows = []
    for f, yrs in (("sc-est2020int-alldata6.csv", range(2010, 2020)), ("sc-est2025-alldata6.csv", range(2020, 2026))):
        b = pd.read_csv(RAWC / f, encoding="latin-1")
        b = b[(b.SEX > 0) & (b.ORIGIN > 0)]
        b["band"] = b.AGE.map(band1)
        for y in yrs:
            rows.append(b.assign(year=y, pop=b[f"POPESTIMATE{y}"].astype(float))[["STATE", "year", "SEX", "ORIGIN", "RACE", "band", "pop"]])
    a = pd.read_csv(RAWC / "st-est00int-alldata.csv", encoding="latin-1")
    a = a[(a.STATE > 0) & (a.SEX > 0) & (a.ORIGIN > 0) & (a.RACE > 0) & (a.AGEGRP > 0)]
    grp = {1: "u18", 2: "u18", 3: "u18", 5: "18_24", 6: "25_34", 7: "25_34", 8: "35_44", 9: "35_44", 10: "45_54",
           11: "45_54", 12: "55_64", 13: "55_64"}
    for y in range(2000, 2010):
        base = a.assign(year=y, pop=a[f"POPESTIMATE{y}"].astype(float))
        g4 = base[base.AGEGRP == 4]
        rest = base[base.AGEGRP != 4].assign(band=lambda t: t.AGEGRP.map(grp).fillna("65"))
        rows += [rest[["STATE", "year", "SEX", "ORIGIN", "RACE", "band", "pop"]],
                 g4.assign(band="u18", pop=g4["pop"] * 0.6)[["STATE", "year", "SEX", "ORIGIN", "RACE", "band", "pop"]],
                 g4.assign(band="18_24", pop=g4["pop"] * 0.4)[["STATE", "year", "SEX", "ORIGIN", "RACE", "band", "pop"]]]
    p = pd.concat(rows, ignore_index=True)
    p["state"] = p.STATE.map(bd.FIPS)
    p = p[p.state.notna()]
    p["race"] = p.RACE.map({1: "white", 2: "black", 3: "aian", 4: "api", 5: "api", 6: "multi"})
    p["ja"] = np.where(p.band == "u18", "j", "a")
    out = {}
    for sx, s in ((1, "m"), (2, "f")):
        q = p[p.SEX == sx].groupby(["state", "year", "band"])["pop"].sum().unstack("band")
        for b in BANDS:
            out[f"{s}_{b}"] = q[b]
    for r in ("white", "black", "api"):
        q = p[p.race == r].groupby(["state", "year", "ja"])["pop"].sum().unstack("ja")
        out[f"{r}_j"], out[f"{r}_a"] = q["j"], q["a"]
    q = p[(p.race == "aian") & (p.ORIGIN == 1)].groupby(["state", "year", "ja"])["pop"].sum().unstack("ja")
    out["aian_j"], out["aian_a"] = q["j"], q["a"]
    q = p[p.ORIGIN == 2].groupby(["state", "year", "ja"])["pop"].sum().unstack("ja")
    out["hisp_j"], out["hisp_a"] = q["j"], q["a"]
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    years = list(range(2000, 2026))
    m = pd.read_parquet(P / "metrics.parquet")
    states = sorted(s for s in m.state.unique() if s != "US") + ["US"]
    idx = pd.MultiIndex.from_product([states, years], names=["state", "year"])
    cov = pd.read_parquet(P / "coverage.parquet").set_index(["state", "year"])
    k = cov.cov_full_year.clip(upper=1.0)
    eth_ok = cov.eth_completeness >= ETH_MIN

    # residents inside the reporting agencies' areas; US = states added up
    pop = census_cells()
    cp = pop.reindex(k.index).mul(k, axis=0)
    us = cp.groupby(level="year").sum()
    us.index = pd.MultiIndex.from_product([["US"], us.index], names=["state", "year"])
    cpa = pd.concat([cp, us]).reindex(idx)
    e = cp[eth_ok.reindex(cp.index).fillna(False)].groupby(level="year")[["hisp_j", "hisp_a"]].sum().reindex(years)
    rnd = lambda s: [None if pd.isna(x) else int(round(x)) for x in s]  # noqa: E731
    popjs = {"c": {col: rnd(cpa[col]) for col in cpa.columns}, "ue": {"hj": rnd(e.hisp_j), "ha": rnd(e.hisp_a)}}
    (OUT / "pop.js").write_text("PPL_POP(" + json.dumps(popjs, separators=(",", ":")) + ");\n")

    # arrests by cell, at the three levels the page uses
    a = arrest_cells()
    cat = pd.read_csv(P / "offenses.csv", dtype=str)
    a = a.merge(cat, on="offense", how="inner")
    cols = list(CELLS)
    lv = {("offense", o): g for o, g in a.groupby("offense")}
    for g, part in a.groupby("offense_group"):
        lv[("group", g)] = part.groupby(["state", "year"], as_index=False)[cols].sum()
    lv[("all", "ALL")] = a[~a.offense.isin(NOT_IN_TOTAL)].groupby(["state", "year"], as_index=False)[cols].sum()

    # check: sex x age cells add up to the arrests behind data.js
    chk = m[(m.state != "US")].set_index(["level", "key", "state", "year"]).arrests.sort_index()
    bad = 0
    total_bytes = 0
    for (level, key), part in lv.items():
        part = part.groupby(["state", "year"])[cols].sum()
        got = part[SEXAGE].sum(axis=1)
        want = chk.loc[(level, key)].reindex(got.index)
        bad += int((np.abs(got - want) > 0.5).sum())
        usp = part.groupby(level="year").sum()
        usp.index = pd.MultiIndex.from_arrays([["US"] * len(usp), usp.index], names=["state", "year"])
        full = pd.concat([part, usp]).reindex(idx)
        pe = part[eth_ok.reindex(part.index).fillna(False)].groupby(level="year").sum().reindex(years)
        jt = pe[[f"{s}_u18" for s in "mf"]].sum(axis=1)
        at = pe[[x for x in SEXAGE]].sum(axis=1) - jt
        js = {"c": {col: rnd(full[col]) for col in cols},
              "ue": {"hj": rnd(pe.hisp_j), "ha": rnd(pe.hisp_a), "nj": rnd(pe.non_j), "na": rnd(pe.non_a), "jt": rnd(jt), "at": rnd(at)}}
        txt = "PPL_LOAD(" + json.dumps(key) + "," + json.dumps(js, separators=(",", ":")) + ");\n"
        (OUT / f"{slug(key)}.js").write_text(txt)
        total_bytes += len(txt)
    print("cells", len(cols), "keys", len(lv), "rows not adding up", bad, f"{total_bytes / 1e6:.2f} MB in all")

    # one file per state (and the US): every offense x year for every cell, for the "arrested for" breakdown.
    # Runaways and suspicion are left out, as in All offenses, so the offenses add up to All offenses.
    offs = [o[0] for o in bd.OFFENSES if o[0] not in NOT_IN_TOTAL and o[0] in set(a.offense)]
    o_ix = pd.MultiIndex.from_product([offs, years], names=["offense", "year"])
    so = a[a.offense.isin(offs)].groupby(["state", "offense", "year"])[cols].sum()
    us_o = so.groupby(level=["offense", "year"]).sum()
    (OUT / "state").mkdir(exist_ok=True)
    sb = 0
    for s in states:
        part = (us_o if s == "US" else so.loc[s] if s in so.index.get_level_values(0) else pd.DataFrame(columns=cols)).reindex(o_ix)
        js = {"o": offs, "c": {col: rnd(part[col]) for col in cols}}
        if s == "US":
            ok = eth_ok.reindex(so.index.droplevel("offense")).fillna(False).to_numpy()
            pe = so[ok].groupby(level=["offense", "year"]).sum().reindex(o_ix)
            jt = pe[[f"{x}_u18" for x in "mf"]].sum(axis=1)
            js["ue"] = {"hj": rnd(pe.hisp_j), "ha": rnd(pe.hisp_a), "nj": rnd(pe.non_j), "na": rnd(pe.non_a),
                        "jt": rnd(jt), "at": rnd(pe[SEXAGE].sum(axis=1) - jt)}
        txt = "PPL_STATE(" + json.dumps(s) + "," + json.dumps(js, separators=(",", ":")) + ");\n"
        (OUT / "state" / f"{s}.js").write_text(txt)
        sb += len(txt)
    # check: offenses add up to All offenses (US, every year)
    al_us = lv[("all", "ALL")].groupby("year")[SEXAGE].sum().sum(axis=1)
    print("state files", len(states), f"{sb / 1e6:.2f} MB;", "US offenses minus All offenses, largest gap:",
          float((us_o[SEXAGE].sum(axis=1).groupby(level="year").sum() - al_us).abs().max()))

    # sanity: US 2025, all offenses
    al = lv[("all", "ALL")].groupby("year")[cols].sum()
    i25 = states.index("US") * len(years) + (2025 - 2000)
    for kk in ("m_u18", "f_u18", "m_25_34", "f_25_34", "black_j", "black_a"):
        print(kk, int(al.loc[2025, kk]), "per 1,000:", round(al.loc[2025, kk] / popjs["c"][kk][i25] * 1e3, 1))


if __name__ == "__main__":
    main()
