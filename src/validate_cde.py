"""Check the cleaned state totals against the FBI Crime Data Explorer's own arrest summaries.

data/raw/validation/cde_arrest_totals_{STATE}_{YEAR}.json were fetched from
  https://api.usa.gov/crime/fbi/cde/arrest/state/{STATE}/all?type=totals&from=01-{YEAR}&to=12-{YEAR}
(or the same path on cde.ucr.cjis.gov/LATEST). Writes reports/validation_cde.csv.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
a = pd.read_parquet(ROOT / "data/processed/state_year_offense.parquet")
a = a[a.agency_set == "all"]
rows = []
for f in sorted((ROOT / "data/raw/validation").glob("cde_arrest_totals_*.json")):
    _, _, _, st, yr = f.stem.split("_")
    d = json.loads(f.read_text())
    ours = a[(a.state == st) & (a.year == int(yr))]
    cde_sex = d["Arrestee Sex"]
    cde_race = d["Arrestee Race"]
    checks = {
        "total arrests": (sum(cde_sex.values()), ours.arrests.sum()),
        "male": (cde_sex.get("Male", 0), ours.male.sum()),
        "female": (cde_sex.get("Female", 0), ours.female.sum()),
        "white": (cde_race.get("White", 0), ours.white.sum()),
        "black": (cde_race.get("Black or African American", 0), ours.black.sum()),
        "american indian / alaska native": (cde_race.get("American Indian or Alaska Native", 0), ours.aian.sum()),
        "asian + pacific islander": (sum(v for k, v in cde_race.items() if "Asian" in k or "Hawaiian" in k), ours.api.sum()),
        "driving under the influence": (d["Offense Name"].get("Drive Under the Influence", 0), ours[ours.offense == "210"].arrests.sum()),
        "larceny-theft": (d["Offense Name"].get("Larceny", 0), ours[ours.offense == "060"].arrests.sum()),
        "aggravated assault": (d["Offense Name"].get("Aggravated Assault", 0), ours[ours.offense == "040"].arrests.sum()),
    }
    for k, (cde, mine) in checks.items():
        rows.append({"state": st, "year": int(yr), "measure": k, "fbi_cde": int(cde), "this_project": int(mine),
                     "difference_pct": round(100 * (mine - cde) / cde, 2) if cde else None})
out = pd.DataFrame(rows)
(ROOT / "reports").mkdir(exist_ok=True)
out.to_csv(ROOT / "reports/validation_cde.csv", index=False)
print(out.to_string(index=False))
