"""Download Census Bureau population estimates by state, year, age, sex, race and Hispanic origin.

Used as denominators for arrest rates per 100,000 people.
  2000-2009  intercensal estimates   (st-est00int-alldata.csv)
  2010-2019  intercensal estimates   (sc-est2020int-alldata6.csv)
  2020-2025  Vintage 2025 estimates  (sc-est2025-alldata6.csv)
Each file is logged to data/raw/manifest.csv (URL, time retrieved, size, SHA-256).
"""
import sys, urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from collect_fbi import ROOT, UA, sha256, log  # noqa: E402

RAW = ROOT / "data" / "raw" / "census"
BASE = "https://www2.census.gov/programs-surveys/popest/datasets/"
FILES = {
    "st-est00int-alldata.csv": BASE + "2000-2010/intercensal/state/st-est00int-alldata.csv",
    "sc-est2020int-alldata6.csv": BASE + "2010-2020/intercensal/state/asrh/sc-est2020int-alldata6.csv",
    "sc-est2025-alldata6.csv": BASE + "2020-2025/state/asrh/sc-est2025-alldata6.csv",
}
DOCS = "https://www2.census.gov/programs-surveys/popest/technical-documentation/file-layouts/"
LAYOUTS = {  # file-layout documents, kept with the data (the 2010-2020 intercensal file
             # uses the same layout as sc-est2020-alldata6)
    "layout-st-est00int-alldata.pdf": DOCS + "2000-2010/intercensal/state/st-est00int-alldata.pdf",
    "layout-sc-est2020-alldata6.pdf": DOCS + "2010-2020/sc-est2020-alldata6.pdf",
    "layout-SC-EST2025-ALLDATA6.pdf": DOCS + "2020-2025/SC-EST2025-ALLDATA6.pdf",
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in {**FILES, **LAYOUTS}.items():
        dest = RAW / name
        if dest.exists() and dest.stat().st_size > 0 and "--force" not in sys.argv:
            print("have", name)
            continue
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                dest.write_bytes(r.read())
        except Exception as e:
            print("FAILED", name, e)
            continue
        log({"source": "U.S. Census Bureau - Population Estimates Program", "page": url, "key": name,
             "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
             "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "bytes": dest.stat().st_size, "sha256": sha256(dest)})
        print("got ", name, f"{dest.stat().st_size:,}")


if __name__ == "__main__":
    main()
