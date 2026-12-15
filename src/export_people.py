"""Arrests by sex and by age group, for the dashboard's Sex and Age filters (reports/dashboard/people.js).

The FBI's arrest files count sex and age for every arrest, but separately from race (the only race split is
under 18 / 18 and over), so these groups cannot be combined with a race.

people.js : window.PPL_DATA = {groups, cpop, n}
  groups  : the ten groups, in the order the page shows them
  cpop[g] : Census residents of group g inside the reporting agencies' areas, for every state and year, in the
            data.js order (state x year). Same method as the race rates: Census population x coverage k, where
            k = residents served by agencies that reported all 12 months / Census state population (capped at 1).
            US = the states added up, state by state, so states that report little do not distort it.
  n[key][g]: arrests of group g for every offense key, state and year (null where data.js has no row).
The page works out rate = n / cpop x 100,000 and share = n / all arrests. Age bands are the ones the FBI and the
Census both use, so no band is estimated.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "dashboard"
AGE = {"u15": ["a00_09", "a10_14"], "a15_19": ["a15_19"], "a20_24": ["a20_24"], "a25_34": ["a25_29", "a30_34"],
       "a35_44": ["a35_39", "a40_44"], "a45_54": ["a45_49", "a50_54"], "a55_64": ["a55_59", "a60_64"], "a65_up": ["a65_up"]}
GROUPS = ["male", "female"] + list(AGE)


def main():
    m = pd.read_parquet(P / "metrics.parquet")
    pop = pd.read_parquet(P / "population.parquet")
    years = list(range(2000, 2026))
    states = sorted(s for s in m.state.unique() if s != "US") + ["US"]
    idx = pd.MultiIndex.from_product([states, years], names=["state", "year"])

    # arrests by group (male/female and the age bands each add up to all arrests)
    for g, cols in AGE.items():
        m[g] = m[cols].sum(axis=1, min_count=1)
    chk = m[m.state != "US"]
    assert np.allclose(chk.male + chk.female, chk.arrests), "male + female != arrests"
    assert np.allclose(chk[list(AGE)].sum(axis=1), chk.arrests), "age bands do not add up to arrests"

    # residents by group, scaled to the reporting agencies' areas
    band2g = {b: g for g, bs in AGE.items() for b in bs}
    ps = pop.groupby(["state", "year", "sex"])["pop"].sum().unstack("sex")
    pa = pop.assign(g=pop.age_band.map(band2g)).groupby(["state", "year", "g"])["pop"].sum().unstack("g")
    cp = ps.join(pa)[GROUPS]
    cov = m[(m.level == "all") & (m.state != "US")].set_index(["state", "year"])["cov_full_year"]
    cp = cp.reindex(cov.index).mul(cov.clip(upper=1.0), axis=0)
    us = cp.groupby(level="year").sum()
    us.index = pd.MultiIndex.from_product([["US"], us.index], names=["state", "year"])
    cp = pd.concat([cp, us]).reindex(idx)
    cpop = {g: [None if pd.isna(x) else int(round(x)) for x in cp[g]] for g in GROUPS}

    n = {}
    keys = m[["level", "key"]].drop_duplicates()
    for _, kd in keys.iterrows():
        sub = m[(m.level == kd.level) & (m.key == kd.key)].set_index(["state", "year"]).reindex(idx)
        n[kd.key] = {g: [None if pd.isna(x) else int(x) for x in sub[g]] for g in GROUPS}

    payload = {"groups": GROUPS, "cpop": cpop, "n": n}
    txt = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (OUT / "people.js").write_text("window.PPL_DATA=" + txt + ";\n")

    # sanity print: US, all offenses
    a = m[(m.state == "US") & (m.level == "all")].set_index("year")
    for y in (2000, 2025):
        i = states.index("US") * len(years) + (y - years[0])
        row = {g: round(a.loc[y, g] / cpop[g][i] * 1e3, 1) for g in GROUPS}
        print(y, "per 1,000:", row, "women share", round(a.loc[y, "female"] / a.loc[y, "arrests"], 3))
    print("people.js", f"{len(txt) / 1e6:.2f} MB", len(n), "keys")


if __name__ == "__main__":
    main()
