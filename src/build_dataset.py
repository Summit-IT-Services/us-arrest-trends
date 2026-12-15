"""Clean and combine the parsed FBI ASR files and Census population into analysis tables.

Inputs : data/interim/{agency,asr_agency,state_month}_{year}.parquet   (from parse_asr.py)
         data/raw/census/*.csv                                          (from collect_census.py)
Outputs: data/processed/
  offenses.csv                 offense catalog: code, name, group
  agency_year.parquet          every agency x year: state, population, months reported
  state_year_offense.parquet   arrests by state x year x offense x agency set (all / full_year),
                               with sex, 13 age bands, race (adult + juvenile) and ethnicity
  state_year_drugs.parquet     drug arrests split into sale / possession x drug type
  state_month.parquet          arrests by state x year x month x offense group (seasonality)
  coverage.parquet             state x year: agencies and population reporting vs Census population
  population.parquet           Census population: state x year x sex x race x Hispanic origin x age band

Cleaning rules (documented in docs/DATA_DICTIONARY.md):
  * 50 states + DC only; territories and federal agencies (state code 98) are left out.
  * Drug (18) and gambling (19) totals: per agency, use the reported total or the sum of its
    sub-codes, whichever is larger (agencies sometimes send only one of them).
  * Sub-codes (161-163 prostitution, 180-189 drugs, 191-193 gambling) never enter totals.
  * 2015 file spells some codes differently: 16A-16C -> 161-163, 30/31 -> 301/302 (human trafficking).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "data" / "interim"
RAWC = ROOT / "data" / "raw" / "census"
OUT = ROOT / "data" / "processed"
YEARS = range(2000, 2026)

STATE_NUM = {'50': 'AK', '01': 'AL', '03': 'AR', '02': 'AZ', '04': 'CA', '05': 'CO', '06': 'CT', '08': 'DC',
             '07': 'DE', '09': 'FL', '10': 'GA', '51': 'HI', '14': 'IA', '11': 'ID', '12': 'IL', '13': 'IN',
             '15': 'KS', '16': 'KY', '17': 'LA', '20': 'MA', '19': 'MD', '18': 'ME', '21': 'MI', '22': 'MN',
             '24': 'MO', '23': 'MS', '25': 'MT', '26': 'NE', '32': 'NC', '33': 'ND', '28': 'NH', '29': 'NJ',
             '30': 'NM', '27': 'NV', '31': 'NY', '34': 'OH', '35': 'OK', '36': 'OR', '37': 'PA', '38': 'RI',
             '39': 'SC', '40': 'SD', '41': 'TN', '42': 'TX', '43': 'UT', '45': 'VA', '44': 'VT', '46': 'WA',
             '48': 'WI', '47': 'WV', '49': 'WY'}
FIPS = {1: 'AL', 2: 'AK', 4: 'AZ', 5: 'AR', 6: 'CA', 8: 'CO', 9: 'CT', 10: 'DE', 11: 'DC', 12: 'FL', 13: 'GA',
        15: 'HI', 16: 'ID', 17: 'IL', 18: 'IN', 19: 'IA', 20: 'KS', 21: 'KY', 22: 'LA', 23: 'ME', 24: 'MD',
        25: 'MA', 26: 'MI', 27: 'MN', 28: 'MS', 29: 'MO', 30: 'MT', 31: 'NE', 32: 'NV', 33: 'NH', 34: 'NJ',
        35: 'NM', 36: 'NY', 37: 'NC', 38: 'ND', 39: 'OH', 40: 'OK', 41: 'OR', 42: 'PA', 44: 'RI', 45: 'SC',
        46: 'SD', 47: 'TN', 48: 'TX', 49: 'UT', 50: 'VT', 51: 'VA', 53: 'WA', 54: 'WV', 55: 'WI', 56: 'WY'}
STATE_NAME = {'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California',
              'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware', 'DC': 'District of Columbia',
              'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho', 'IL': 'Illinois', 'IN': 'Indiana',
              'IA': 'Iowa', 'KS': 'Kansas', 'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
              'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi', 'MO': 'Missouri',
              'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada', 'NH': 'New Hampshire', 'NJ': 'New Jersey',
              'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio',
              'OK': 'Oklahoma', 'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
              'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont',
              'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming'}

OFFENSES = [  # code, name, group  (top level: these add up to all arrests)
    ("011", "Murder and nonnegligent manslaughter", "Violent crime"),
    ("020", "Rape", "Violent crime"),
    ("030", "Robbery", "Violent crime"),
    ("040", "Aggravated assault", "Violent crime"),
    ("050", "Burglary", "Property crime"),
    ("060", "Larceny-theft", "Property crime"),
    ("070", "Motor vehicle theft", "Property crime"),
    ("090", "Arson", "Property crime"),
    ("080", "Simple assault", "Simple assault"),
    ("18", "Drug abuse violations", "Drug offenses"),
    ("210", "Driving under the influence", "DUI and alcohol"),
    ("220", "Liquor law violations", "DUI and alcohol"),
    ("230", "Drunkenness", "DUI and alcohol"),
    ("150", "Weapons: carrying, possessing", "Weapons"),
    ("100", "Forgery and counterfeiting", "Fraud and financial"),
    ("110", "Fraud", "Fraud and financial"),
    ("120", "Embezzlement", "Fraud and financial"),
    ("130", "Stolen property: buying, receiving", "Fraud and financial"),
    ("140", "Vandalism", "Vandalism"),
    ("160", "Prostitution and commercialized vice", "Sex offenses"),
    ("170", "Sex offenses (except rape, prostitution)", "Sex offenses"),
    ("301", "Human trafficking: commercial sex acts", "Sex offenses"),
    ("302", "Human trafficking: involuntary servitude", "Other offenses"),
    ("200", "Offenses against the family and children", "Family offenses"),
    ("240", "Disorderly conduct", "Public order"),
    ("250", "Vagrancy", "Public order"),
    ("270", "Suspicion", "Public order"),
    ("280", "Curfew and loitering (under 18)", "Public order"),
    ("290", "Runaways (under 18)", "Public order"),
    ("19", "Gambling", "Other offenses"),
    ("012", "Manslaughter by negligence", "Other offenses"),
    ("260", "All other offenses (except traffic)", "Other offenses"),
]
DRUGS = [("181", "Sale", "Opium or cocaine"), ("182", "Sale", "Marijuana"), ("183", "Sale", "Synthetic narcotics"),
         ("184", "Sale", "Other dangerous drugs"), ("186", "Possession", "Opium or cocaine"),
         ("187", "Possession", "Marijuana"), ("188", "Possession", "Synthetic narcotics"),
         ("189", "Possession", "Other dangerous drugs")]
RECODE_2015 = {"16A": "161", "16B": "162", "16C": "163", "300": "301", "310": "302"}

C = [f"c{i:03d}" for i in range(1, 57)]
c = lambda *ix: [f"c{i:03d}" for i in ix]  # noqa: E731
MALE, FEMALE = c(*range(1, 23)), c(*range(23, 45))
JUV = c(1, 2, 3, 4, 5, 6, 23, 24, 25, 26, 27, 28)
AGE_BANDS = {  # aligned with Census 5-year groups
    "a00_09": c(1, 23), "a10_14": c(2, 3, 24, 25), "a15_19": c(4, 5, 6, 7, 8, 26, 27, 28, 29, 30),
    "a20_24": c(9, 10, 11, 12, 13, 31, 32, 33, 34, 35), "a25_29": c(14, 36), "a30_34": c(15, 37),
    "a35_39": c(16, 38), "a40_44": c(17, 39), "a45_49": c(18, 40), "a50_54": c(19, 41), "a55_59": c(20, 42),
    "a60_64": c(21, 43), "a65_up": c(22, 44)}
RACE = {"white_adult": c(45), "black_adult": c(46), "aian_adult": c(47), "api_adult": c(48),
        "white_juv": c(49), "black_juv": c(50), "aian_juv": c(51), "api_juv": c(52)}
ETH = {"hisp": c(53, 55), "nonhisp": c(54, 56)}


def measures(df):
    """Turn the 56 FBI arrest codes into named measures."""
    out = pd.DataFrame(index=df.index)
    out["arrests"] = df[MALE + FEMALE].sum(axis=1)
    out["male"] = df[MALE].sum(axis=1)
    out["female"] = df[FEMALE].sum(axis=1)
    out["juvenile"] = df[JUV].sum(axis=1)
    out["adult"] = out["arrests"] - out["juvenile"]
    for k, cols in AGE_BANDS.items():
        out[k] = df[cols].sum(axis=1)
    for k, cols in {**RACE, **ETH}.items():
        out[k] = df[cols].sum(axis=1)
    for r in ("white", "black", "aian", "api"):
        out[r] = out[f"{r}_adult"] + out[f"{r}_juv"]
    out["race_known"] = out[["white", "black", "aian", "api"]].sum(axis=1)
    out["eth_known"] = out["hisp"] + out["nonhisp"]
    return out


def pick_total(d, candidates, new_code):
    """Per agency, use whichever way of counting an offense gives the most arrests: the reported total,
    its subtotals, or the sum of its detail codes. Agencies sometimes send only one of these, and in the
    2017-2018 files the total records were cut off at 471 bytes (see parse_asr.py)."""
    sums = [d[d.offense.isin(codes)].groupby("ori")[C].sum() for codes in candidates]
    idx = sums[0].index
    for s in sums[1:]:
        idx = idx.union(s.index)
    sums = [s.reindex(idx, fill_value=0) for s in sums]
    tots = np.column_stack([s[MALE + FEMALE].sum(axis=1).to_numpy() for s in sums])
    choice = tots.argmax(axis=1)  # ties go to the first (the reported total)
    best = sums[0].copy()
    for i in range(1, len(sums)):
        best[choice == i] = sums[i][choice == i]
    best = best.reset_index()
    best["offense"] = new_code
    best["year"] = d["year"].iloc[0]
    return best, int((choice > 0).sum())


DRUG_CANDIDATES = [["18"], ["180", "185"], ["181", "182", "183", "184", "186", "187", "188", "189"]]
GAMBLING_CANDIDATES = [["19"], ["191", "192", "193"]]
PROSTITUTION_CANDIDATES = [["160"], ["161", "162", "163"]]


def build_arrests():
    agencies, rows, drugs, months, notes = [], [], [], [], []
    top = [o[0] for o in OFFENSES]
    for y in YEARS:
        ag = pd.read_parquet(INT / f"agency_{y}.parquet")
        ag["state"] = ag["state_code"].map(STATE_NUM)
        ag = ag[ag["state"].notna()].copy()
        ag["full_year"] = ag["months_reported"] == 12
        agencies.append(ag)
        d = pd.read_parquet(INT / f"asr_agency_{y}.parquet")
        d["offense"] = d["offense"].replace(RECODE_2015)
        d = d[d["ori"].isin(ag["ori"])]
        drug, n_drug_sub = pick_total(d, DRUG_CANDIDATES, "18")
        gamb, n_gamb_sub = pick_total(d, GAMBLING_CANDIDATES, "19")
        pros, n_pros_sub = pick_total(d, PROSTITUTION_CANDIDATES, "160")
        main = pd.concat([d[d.offense.isin(set(top) - {"18", "19", "160"})], drug, gamb, pros], ignore_index=True)
        notes.append({"year": y, "drug_total_from_subcodes": n_drug_sub, "gambling_total_from_subcodes": n_gamb_sub,
                      "prostitution_total_from_subcodes": n_pros_sub,
                      "unknown_codes": sorted(set(d.offense) - set(top) - {"180", "185", "161", "162", "163",
                                                                           "191", "192", "193"} - {x[0] for x in DRUGS})})
        meta = ag.set_index("ori")[["state", "full_year"]]
        for name, part, keep in (("main", main, top), ("drug", d[d.offense.isin([x[0] for x in DRUGS])], None)):
            part = part.join(meta, on="ori")
            m = measures(part)
            m[["year", "state", "offense", "full_year"]] = part[["year", "state", "offense", "full_year"]]
            for agset in ("all", "full_year"):
                sel = m if agset == "all" else m[m["full_year"]]
                g = sel.drop(columns="full_year").groupby(["year", "state", "offense"], as_index=False).sum()
                g["agency_set"] = agset
                (rows if name == "main" else drugs).append(g)
        sm = pd.read_parquet(INT / f"state_month_{y}.parquet")
        sm["state"] = sm["ori_state"].replace({"NB": "NE"})
        sm = sm[sm["state"].isin(STATE_NAME)]
        sm["offense"] = sm["offense"].replace(RECODE_2015)
        piv = sm.pivot_table(index=["year", "state", "month"], columns="offense", values="arrests",
                             aggfunc="sum", fill_value=0)
        for tot, subs in (("18", ["180", "185"]), ("19", ["191", "192", "193"])):
            s = piv[[x for x in subs if x in piv]].sum(axis=1)
            piv[tot] = np.maximum(piv[tot] if tot in piv else 0, s)
        long = piv[[x for x in top if x in piv]].stack().rename("arrests").reset_index()
        months.append(long)
        print(y, "done", flush=True)
    return (pd.concat(agencies, ignore_index=True), pd.concat(rows, ignore_index=True),
            pd.concat(drugs, ignore_index=True), pd.concat(months, ignore_index=True), pd.DataFrame(notes))


def age_band(age):
    return "a65_up" if age >= 65 else f"a{(age // 5) * 5:02d}_{(age // 5) * 5 + 4:02d}" if age >= 10 else "a00_09"


RACE6 = {1: "white", 2: "black", 3: "aian", 4: "asian", 5: "nhpi", 6: "multi"}


def build_population():
    """Census July 1 estimates -> state x year x sex x race x origin x age band."""
    parts = []
    a = pd.read_csv(RAWC / "st-est00int-alldata.csv", encoding="latin-1")
    a = a[(a.STATE > 0) & (a.SEX > 0) & (a.ORIGIN > 0) & (a.RACE > 0) & (a.AGEGRP > 0)]
    agegrp = {1: "a00_09", 2: "a00_09", 3: "a10_14", 4: "a15_19", 5: "a20_24", 6: "a25_29", 7: "a30_34",
              8: "a35_39", 9: "a40_44", 10: "a45_49", 11: "a50_54", 12: "a55_59", 13: "a60_64"}
    a["age_band"] = a.AGEGRP.map(agegrp).fillna("a65_up")
    for y in range(2000, 2010):
        parts.append(a.assign(year=y, pop=a[f"POPESTIMATE{y}"])[["STATE", "year", "SEX", "ORIGIN", "RACE", "age_band", "pop"]])
    for f, yrs in (("sc-est2020int-alldata6.csv", range(2010, 2020)), ("sc-est2025-alldata6.csv", range(2020, 2026))):
        b = pd.read_csv(RAWC / f, encoding="latin-1")
        b = b[(b.SEX > 0) & (b.ORIGIN > 0)]
        b["age_band"] = b.AGE.map(age_band)
        for y in yrs:
            parts.append(b.assign(year=y, pop=b[f"POPESTIMATE{y}"])[["STATE", "year", "SEX", "ORIGIN", "RACE", "age_band", "pop"]])
    p = pd.concat(parts, ignore_index=True)
    p["state"] = p.STATE.map(FIPS)
    p = p[p.state.notna()]
    p["sex"] = p.SEX.map({1: "male", 2: "female"})
    p["hispanic"] = p.ORIGIN.map({1: "non-hispanic", 2: "hispanic"})
    p["race"] = p.RACE.map(RACE6)
    p = p.groupby(["state", "year", "sex", "race", "hispanic", "age_band"], as_index=False)["pop"].sum()
    p["pop"] = p["pop"].astype("int64")
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(OFFENSES, columns=["offense", "offense_name", "offense_group"]).to_csv(OUT / "offenses.csv", index=False)
    pop = build_population()
    pop.to_parquet(OUT / "population.parquet", index=False)
    print("population rows", len(pop))
    ag, arr, drugs, months, notes = build_arrests()
    keep = ["year", "state", "ori", "agency_name", "group", "division", "msa", "county", "core_city",
            "covered_by", "population", "months_reported", "zero_data_months", "race_indicator", "full_year"]
    ag[keep].to_parquet(OUT / "agency_year.parquet", index=False)
    cat = pd.DataFrame(OFFENSES, columns=["offense", "offense_name", "offense_group"])
    arr = arr.merge(cat, on="offense", how="left")
    arr.to_parquet(OUT / "state_year_offense.parquet", index=False)
    dcat = pd.DataFrame(DRUGS, columns=["offense", "drug_activity", "drug_type"])
    drugs.merge(dcat, on="offense", how="left").to_parquet(OUT / "state_year_drugs.parquet", index=False)
    months.merge(cat, on="offense", how="left").to_parquet(OUT / "state_month.parquet", index=False)
    notes.to_csv(OUT / "cleaning_notes.csv", index=False)

    # coverage: how much of each state's population the reporting agencies serve
    tot_pop = pop.groupby(["state", "year"])["pop"].sum().rename("census_pop")
    rep = ag[ag.months_reported > 0]
    cov = pd.DataFrame({
        "agencies_reporting": rep.groupby(["state", "year"]).size(),
        "agencies_full_year": rep[rep.full_year].groupby(["state", "year"]).size(),
        "pop_reporting": rep.groupby(["state", "year"])["population"].sum(),
        "pop_full_year": rep[rep.full_year].groupby(["state", "year"])["population"].sum(),
        "pop_month_weighted": (rep.population * rep.months_reported / 12).groupby([rep.state, rep.year]).sum(),
    }).join(tot_pop, how="right").fillna(0).reset_index()
    for k in ("pop_reporting", "pop_full_year", "pop_month_weighted"):
        cov[k.replace("pop_", "cov_")] = (cov[k] / cov["census_pop"]).clip(upper=1.0).round(4)
    fy = arr[arr.agency_set == "full_year"].groupby(["state", "year"])[["arrests", "race_known", "eth_known"]].sum()
    cov = cov.merge(fy.reset_index(), on=["state", "year"], how="left")
    cov["race_completeness"] = (cov.race_known / cov.arrests).round(4)
    cov["eth_completeness"] = (cov.eth_known / cov.arrests).round(4)
    cov["state_name"] = cov.state.map(STATE_NAME)
    cov.drop(columns=["arrests", "race_known", "eth_known"]).to_parquet(OUT / "coverage.parquet", index=False)
    print(notes.to_string())
    print("rows:", {k: len(v) for k, v in (("agency_year", ag), ("state_year_offense", arr), ("drugs", drugs), ("months", months))})


if __name__ == "__main__":
    main()
