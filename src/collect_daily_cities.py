"""Download daily arrest counts from three city open-data portals (for the full-moon analysis).

The FBI files are monthly, so a day-level question needs record-level data with dates:
  NYC  NYPD Arrests Data (Historic) 8h9b-rp9u + Year to Date uip8-fykc   (data.cityofnewyork.us)
  LA   LAPD Arrest Data 2010-2019 yru6-6re4 + 2020-present amvf-fr72     (data.lacity.org)
  CHI  Chicago Crimes - 2001 to present ijzp-q8t2 (reported crimes; 'arrest' = an arrest was made)
Only counts per day (and per broad category) are requested, through each portal's public SODA API,
so no record about any person is downloaded. Each response is saved under data/raw/cities/ and logged
in data/raw/manifest.csv.
"""
import json, sys, time, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from collect_fbi import ROOT, UA, sha256, log  # noqa: E402

RAW = ROOT / "data" / "raw" / "cities"
QUERIES = {
    "nyc_hist_by_day_cat": ("https://data.cityofnewyork.us/resource/8h9b-rp9u.json",
                            "SELECT date_trunc_ymd(arrest_date) AS day, law_cat_cd, count(*) AS n GROUP BY day, law_cat_cd"),
    "nyc_ytd_by_day_cat": ("https://data.cityofnewyork.us/resource/uip8-fykc.json",
                           "SELECT date_trunc_ymd(arrest_date) AS day, law_cat_cd, count(*) AS n GROUP BY day, law_cat_cd"),
    "la_2010_2019_by_day": ("https://data.lacity.org/resource/yru6-6re4.json",
                            "SELECT date_trunc_ymd(arst_date) AS day, arst_typ_cd, count(*) AS n GROUP BY day, arst_typ_cd"),
    "la_2020_on_by_day": ("https://data.lacity.org/resource/amvf-fr72.json",
                          "SELECT date_trunc_ymd(arst_date) AS day, arst_typ_cd, count(*) AS n GROUP BY day, arst_typ_cd"),
    "chi_crimes_by_day_arrest": ("https://data.cityofchicago.org/resource/ijzp-q8t2.json",
                                 "SELECT date_trunc_ymd(date) AS day, arrest, count(*) AS n GROUP BY day, arrest"),
}


def fetch(name, base, soql):
    rows, offset, page = [], 0, 50000
    while True:
        q = f"{soql} LIMIT {page} OFFSET {offset}"
        url = base + "?" + urllib.parse.urlencode({"$query": q})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r:
                    chunk = json.loads(r.read())
                break
            except Exception as e:
                print(" retry", attempt + 1, e, flush=True)
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"{name}: failed")
        rows += chunk
        if len(chunk) < page:
            return rows
        offset += page


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (base, soql) in QUERIES.items():
        dest = RAW / f"{name}.json"
        if dest.exists() and "--force" not in sys.argv:
            print("have", name)
            continue
        t0 = time.time()
        rows = fetch(name, base, soql)
        dest.write_text(json.dumps({"source": base, "query": soql, "rows": rows}))
        log({"source": "City open data (Socrata SODA API) - daily counts", "page": base, "key": soql,
             "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
             "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "bytes": dest.stat().st_size, "sha256": sha256(dest)})
        print(f"got {name}: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
