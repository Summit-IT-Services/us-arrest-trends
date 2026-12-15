"""Analysis-ready metrics: arrest rates by state, year, offense and race, with data-quality flags.

Input : data/processed/{state_year_offense,coverage,population}.parquet, offenses.csv
Output: data/processed/metrics.parquet   one row per state (or 'US') x year x offense level

Method (also in docs/METHODOLOGY.md)
  * Only agencies that reported all 12 months are used (agency_set == 'full_year').
  * Coverage k = population served by those agencies / Census state population (capped at 1).
  * Rate per 100k            = arrests / population served x 100,000
  * Race rate per 100k       = race arrests, scaled up for arrests with unknown race,
                               (AIAN population = non-Hispanic AIAN only; see the note at the population step)
                               / (Census race population x k) x 100,000
  * Hispanic rate per 100k   = same, with Hispanic arrests and Hispanic population; only when
                               ethnicity was recorded for >= 80% of arrests (mostly 2017 and later)
  * Ratio to white rate      = race rate / white rate (relative rate index)
  * US rows add the states up; race populations are summed state by state as (race pop x k), so states
    that report little (e.g. Florida before 2017) do not distort the national denominators.
  * Flags: cov_ok (k >= 0.60), race_ok (race known for >= 90% of arrests), eth_ok (>= 80%).
  * "All offenses" leaves out runaways (290) and suspicion (270): not crimes, and the FBI stopped
    collecting both in 2010.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
COV_MIN, RACE_MIN, ETH_MIN = 0.60, 0.90, 0.80
NOT_IN_TOTAL = {"270", "290"}
RACES = ["white", "black", "aian", "api"]
SUM = ["arrests", "male", "female", "juvenile", "adult", "white", "black", "aian", "api", "race_known",
       "hisp", "nonhisp", "eth_known", "a00_09", "a10_14", "a15_19", "a20_24", "a25_29", "a30_34", "a35_39",
       "a40_44", "a45_49", "a50_54", "a55_59", "a60_64", "a65_up"]


def main():
    a = pd.read_parquet(P / "state_year_offense.parquet")
    a = a[a.agency_set == "full_year"]
    cat = pd.read_csv(P / "offenses.csv", dtype=str)
    cov = pd.read_parquet(P / "coverage.parquet")
    pop = pd.read_parquet(P / "population.parquet")

    # three levels: each offense, each offense group, all offenses
    off = a.assign(level="offense", key=a.offense)
    grp = a.groupby(["state", "year", "offense_group"], as_index=False)[SUM].sum()
    grp = grp.assign(level="group", key=grp.offense_group)
    tot = a[~a.offense.isin(NOT_IN_TOTAL)].groupby(["state", "year"], as_index=False)[SUM].sum()
    tot = tot.assign(level="all", key="ALL")
    m = pd.concat([off[["state", "year", "level", "key"] + SUM], grp[["state", "year", "level", "key"] + SUM],
                   tot[["state", "year", "level", "key"] + SUM]], ignore_index=True)

    # population by race (race alone, any origin) and Hispanic origin
    # American Indian or Alaska Native: non-Hispanic residents only. Census estimates count a fast-growing
    # number of Hispanic people of Indigenous Latin American origin as AIAN (0.6M in 2000, 4.7M in 2025);
    # police rarely record them as AIAN, so the full count would push AIAN rates down artificially.
    pr = pop.assign(race=pop.race.replace({"asian": "api", "nhpi": "api"}))
    aian_all = pr[pr.race == "aian"].groupby(["state", "year"])["pop"].sum().rename("pop_aian_all")
    pr = pr[~((pr.race == "aian") & (pr.hispanic == "hispanic"))]
    rp = pr.pivot_table(index=["state", "year"], columns="race", values="pop", aggfunc="sum")
    rp.columns = [f"pop_{c}" for c in rp.columns]
    rp = rp.join(aian_all)
    rp["pop_hisp"] = pop[pop.hispanic == "hispanic"].groupby(["state", "year"])["pop"].sum()
    rp = rp.reset_index()
    base = cov[["state", "year", "state_name", "census_pop", "pop_full_year", "agencies_full_year",
                "agencies_reporting", "cov_full_year", "race_completeness", "eth_completeness"]].merge(rp, on=["state", "year"])
    k = base.cov_full_year.clip(upper=1.0)
    for r in RACES + ["hisp", "multi"]:
        base[f"cpop_{r}"] = base[f"pop_{r}"] * k  # race population inside the reporting agencies' areas
    m = m.merge(base, on=["state", "year"], how="left")

    # US rows: sum states (denominators summed state by state)
    num = SUM + ["census_pop", "pop_full_year", "agencies_full_year", "agencies_reporting"] + \
        [f"pop_{r}" for r in RACES + ["hisp", "multi"]] + [f"cpop_{r}" for r in RACES + ["hisp", "multi"]]
    us_all = m.groupby(["year", "level", "key"], as_index=False)[num].sum()
    us_all["state"], us_all["state_name"] = "US", "United States"
    us_all["cov_full_year"] = (us_all.pop_full_year / us_all.census_pop).round(4)
    us_all["race_completeness"] = (us_all.race_known / us_all.arrests).round(4)
    us_all["eth_completeness"] = (us_all.eth_known / us_all.arrests).round(4)
    # national Hispanic figures only from states that recorded ethnicity well
    eth_states = base[base.eth_completeness >= ETH_MIN][["state", "year"]]
    me = m.merge(eth_states, on=["state", "year"])
    us_eth = me.groupby(["year", "level", "key"], as_index=False)[["hisp", "eth_known", "arrests", "cpop_hisp"]].sum()
    us_eth = us_eth.rename(columns={"hisp": "hisp_e", "eth_known": "eth_known_e", "arrests": "arrests_e", "cpop_hisp": "cpop_hisp_e"})
    us_all = us_all.merge(us_eth, on=["year", "level", "key"], how="left")
    m = pd.concat([m, us_all], ignore_index=True)

    # rates and shares
    with np.errstate(divide="ignore", invalid="ignore"):
        m["rate"] = m.arrests / m.pop_full_year * 1e5
        scale = m.arrests / m.race_known
        for r in RACES:
            m[f"rate_{r}"] = m[r] * scale / m[f"cpop_{r}"] * 1e5
            m[f"share_{r}"] = m[r] / m.race_known
            m[f"popshare_{r}"] = m[f"pop_{r}"] / (m[[f"pop_{x}" for x in RACES]].sum(axis=1))
        for r in ("black", "aian", "api"):
            m[f"ratio_{r}_to_white"] = m[f"rate_{r}"] / m.rate_white
        # Hispanic: state rows use their own figures; US rows use only states with good ethnicity data
        is_us = m.state == "US"
        h = np.where(is_us, m.hisp_e, m.hisp)
        ek = np.where(is_us, m.eth_known_e, m.eth_known)
        ar = np.where(is_us, m.arrests_e, m.arrests)
        cp = np.where(is_us, m.cpop_hisp_e, m.cpop_hisp)
        m["rate_hisp"] = h * (ar / ek) / cp * 1e5
        m["share_hisp"] = h / ek
        m["share_male"] = m.male / m.arrests
        m["share_juvenile"] = m.juvenile / m.arrests
    m = m.replace([np.inf, -np.inf], np.nan)
    m["cov_ok"] = m.cov_full_year >= COV_MIN
    m["race_ok"] = m.race_completeness >= RACE_MIN
    m["eth_ok"] = m.eth_completeness >= ETH_MIN
    if "hisp_e" in m:
        m.loc[m.state == "US", "eth_ok"] = m.loc[m.state == "US", "eth_known_e"].fillna(0) > 0
    m.loc[~m.eth_ok, ["rate_hisp", "share_hisp"]] = np.nan
    names = dict(zip(cat.offense, cat.offense_name))
    m["label"] = np.where(m.level == "offense", m.key.map(names), np.where(m.level == "all", "All offenses", m.key))
    m = m.drop(columns=[c for c in ("hisp_e", "eth_known_e", "arrests_e", "cpop_hisp_e") if c in m])
    m.to_parquet(P / "metrics.parquet", index=False)
    us = m[(m.state == "US") & (m.level == "all")].set_index("year")
    print(us[["arrests", "rate", "cov_full_year", "rate_white", "rate_black", "rate_aian", "rate_api", "rate_hisp",
              "ratio_black_to_white"]].round(2).to_string())
    print("rows", len(m))


if __name__ == "__main__":
    main()
