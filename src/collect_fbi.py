"""Download the FBI UCR Arrest (ASR) master files from the Crime Data Explorer.

Source page: https://cde.ucr.cjis.gov/LATEST/webapp/#/pages/downloads  ("Master File Downloads" -> Arrest)
The page's download button asks /LATEST/s3/signedurl for a short-lived S3 link; this script does the same.

Every file is logged to data/raw/manifest.csv with the key, time retrieved (UTC), size and SHA-256,
so the raw inputs of the project can be traced and re-checked.

Usage:  python src/collect_fbi.py [first_year] [last_year] [--force]
"""
import csv, hashlib, json, sys, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fbi_asr"
MANIFEST = ROOT / "data" / "raw" / "manifest.csv"
SIGN = "https://cde.ucr.cjis.gov/LATEST/s3/signedurl?key="
PAGE = "https://cde.ucr.cjis.gov/LATEST/webapp/#/pages/downloads"
UA = {"User-Agent": "Mozilla/5.0 (research data download; us-arrest-trends)"}


def get(url, timeout=600):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(row):
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def fetch(key, dest, force=False):
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  have {dest.name} ({dest.stat().st_size:,} bytes)")
        return True
    signed = json.loads(get(SIGN + key, 60)).get(key)
    if not signed:
        print(f"  NOT FOUND {key}")
        return False
    data = get(signed)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    log({"source": "FBI Crime Data Explorer - Master File Downloads (Arrest/ASR)",
         "page": PAGE, "key": key, "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
         "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    print(f"  got  {dest.name} ({dest.stat().st_size:,} bytes)")
    return True


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    y0 = int(args[0]) if args else 2000
    y1 = int(args[1]) if len(args) > 1 else 2025
    RAW.mkdir(parents=True, exist_ok=True)
    fetch("master_files/asr/asr-help.zip", RAW / "asr-help.zip", force)
    for y in range(y0, y1 + 1):
        print(y)
        for attempt in range(3):
            try:
                fetch(f"master_files/asr/asr-{y}.zip", RAW / f"asr-{y}.zip", force)
                break
            except Exception as e:  # network hiccup: wait and retry
                print(f"  retry {attempt + 1}: {e}")
                time.sleep(10 * (attempt + 1))
        time.sleep(2)  # be polite to the public server


if __name__ == "__main__":
    main()
