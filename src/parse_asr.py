"""Parse the FBI ASR monthly master files (fixed width, 471 bytes) into tidy parquet files.

Layout: data/raw/fbi_asr/help/help/ASR MONTHLY 1980 to Current.pdf
Record types, told apart by month (pos 14-15) and offense (pos 18-20):
  month 00                 agency header  (ORI, population, name, group ...)
  month 01-12, offense 000 monthly header (one per month the agency reported)
  month 01-12, other       offense detail (up to 56 pairs of arrest-code + count)

Outputs per year in data/interim/:
  agency_{y}.parquet        one row per agency: header fields + months reported + total arrests
  asr_agency_{y}.parquet    one row per agency x offense: 56 counts summed over the year (c001..c056)
  state_month_{y}.parquet   arrests by state x month x offense (for seasonality)
  codes_{y}.json            every raw offense code seen and how often (audit trail)

Usage: python src/parse_asr.py [first_year] [last_year] [--workers N]
"""
import io, json, sys, time, zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fbi_asr"
OUT = ROOT / "data" / "interim"
NCODE = 57  # arrest codes 000..056 (000 is padding and is dropped)

# Older files use letter codes; newer files use the 3-digit summarized codes. Map both to one set.
OLD = {"01A": "011", "01B": "012", "18A": "181", "18B": "182", "18C": "183", "18D": "184",
       "18E": "186", "18F": "187", "18G": "188", "18H": "189", "19A": "191", "19B": "192", "19C": "193"}


def norm_offense(raw: bytes) -> str:
    s = raw.decode("ascii", "replace")
    if s in OLD:
        return OLD[s]
    t = s.strip()
    if t in ("18", "19"):  # drug / gambling totals keep their 2-digit code
        return t
    if len(t) == 2 and t.isdigit():  # '02 ' -> '020', '20 ' -> '200'
        return t + "0"
    return t


def _open(z, name):
    f = z.open(name)
    if name.lower().endswith(".zip"):
        inner = zipfile.ZipFile(io.BytesIO(f.read()))
        f = inner.open([n for n in inner.namelist() if not n.endswith("/")][0])
    return f


def _max_len(z, name, n=3000):
    f = _open(z, name)
    m = 0
    for i, line in enumerate(f):
        if i >= n:
            break
        m = max(m, len(line.rstrip(b"\r\n")))
    return m


def open_monthly(year):
    """The file names change from year to year (asr2000mth.zip, ASR14.zip, 2015_ASRMNTH_..., ASR2016.TXT,
    asr_monthly-2023.txt), so pick the monthly file by its record length: monthly records are 471 bytes,
    the yearly summaries (sum01/sum12/6-month) are 564."""
    z = zipfile.ZipFile(RAW / f"asr-{year}.zip")
    names = [n for n in z.namelist() if not n.endswith("/")]
    hint = [n for n in names if any(k in n.lower() for k in ("mth", "mnth", "monthly"))]
    order = hint + [n for n in names if n not in hint]
    for n in order:
        if _max_len(z, n) <= 471:
            return n, _open(z, n)
    raise FileNotFoundError(f"no 471-byte monthly file in asr-{year}.zip: {names}")


MAXLEN = 471
MARKERS = {b"111", b"222", b"333", b"444"}


def pair_codes(line, n, width):
    """Arrest codes of the first n pairs, or None if they do not read as a valid record: codes 1-56 in
    rising order, optionally followed by 000 padding (padding never comes before a real code)."""
    out = []
    padded = False
    for k in range(n):
        p = 23 + width * k
        if p + 3 > MAXLEN:  # record cut off before this pair
            break
        cc = line[p:p + 3]
        if cc in MARKERS:  # 2015 files put 111/222/333/444 between the age and race codes
            continue
        if not cc.isdigit() or int(cc) > 56:
            return None
        v = int(cc)
        if v == 0:
            padded = True
        elif padded or (out and v <= out[-1]):
            return None
        else:
            out.append(v)
    return out


def parse_year(year):
    t0 = time.time()
    src, f = open_monthly(year)
    agencies = {}
    months = defaultdict(set)
    zero_months = defaultdict(set)
    race_flag = defaultdict(Counter)
    counts = defaultdict(lambda: np.zeros(NCODE, dtype=np.int64))
    state_month = Counter()
    raw_codes = Counter()
    wide, unreadable, truncated = Counter(), Counter(), Counter()
    bad = 0
    federal = 0
    for line in f:
        line = line.rstrip(b"\r\n")
        if line[1:3] == b"98":  # federal agencies: 9-character ORI shifts every field; not a state
            federal += 1
            continue
        line = line.ljust(MAXLEN)
        if line[0:1] != b"3":
            bad += 1
            continue
        ori = line[3:10].decode("ascii", "replace")
        mo = line[13:15]
        if mo == b"00":
            agencies[ori] = dict(
                state_code=line[1:3].decode(), ori=ori, group=line[10:12].decode().strip(),
                division=line[12:13].decode(), msa=line[17:20].decode().strip(),
                county=line[20:23].decode().strip(), suburban=line[28:29].decode().strip(),
                core_city=line[29:30].decode().strip(), covered_by=line[30:31].decode().strip(),
                population=int(line[31:40]) if line[31:40].strip().isdigit() else 0,
                agency_name=line[40:64].decode("latin-1").strip(),
                state_name=line[64:70].decode("latin-1").strip())
            continue
        if not mo.isdigit() or not (1 <= int(mo) <= 12):
            bad += 1
            continue
        m = int(mo)
        off_raw = line[17:20]
        if off_raw == b"000":
            months[ori].add(m)
            if line[23:24] == b"1":
                zero_months[ori].add(m)
            race_flag[ori][line[21:22].decode()] += 1
            continue
        raw_codes[off_raw.decode("ascii", "replace")] += 1
        off = norm_offense(off_raw)
        months[ori].add(m)
        occ = line[20:23]
        n = min(int(occ) if occ.strip().isdigit() else 56, 56)
        # Normal pairs are code(3)+count(5). In the 2017-2018 files the drug, prostitution and gambling
        # total records use code(3)+count(9) and are cut off at 471 bytes; detect that from the codes.
        width = 8
        if pair_codes(line, n, 8) is None and pair_codes(line, n, 12) is not None:
            width = 12
            wide[off] += 1
            if 23 + 12 * n > MAXLEN:
                truncated[(ori, off)] += 1
        elif pair_codes(line, n, 8) is None:
            unreadable[off] += 1
        arr = counts[(ori, off)]
        total = 0
        for k in range(n):
            p = 23 + width * k
            if p + width > MAXLEN:
                break
            c = line[p:p + 3]
            v = line[p + 3:p + width]
            if not c.strip().isdigit() or not v.strip().isdigit():
                continue
            ci = int(c)
            if 1 <= ci <= 56:
                val = int(v)
                arr[ci] += val
                if ci <= 44:  # male + female age codes = every arrest once
                    total += val
        state_month[(ori[:2], m, off)] += total
    # ---- write
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for (ori, off), arr in counts.items():
        rows.append([year, ori, off] + arr[1:].tolist())
    cols = ["year", "ori", "offense"] + [f"c{i:03d}" for i in range(1, NCODE)]
    det = pd.DataFrame(rows, columns=cols)
    for c in cols[3:]:
        det[c] = det[c].astype("int32")
    det.to_parquet(OUT / f"asr_agency_{year}.parquet", index=False)

    ag = pd.DataFrame(list(agencies.values()))
    all_oris = set(agencies) | set(months)
    missing_hdr = all_oris - set(agencies)
    if missing_hdr:  # detail rows with no agency header: keep them with what we know
        ag = pd.concat([ag, pd.DataFrame({"ori": sorted(missing_hdr)})], ignore_index=True)
    ag["year"] = year
    ag["months_reported"] = ag["ori"].map(lambda o: len(months.get(o, ())))
    ag["zero_data_months"] = ag["ori"].map(lambda o: len(zero_months.get(o, ())))
    ag["race_indicator"] = ag["ori"].map(lambda o: race_flag[o].most_common(1)[0][0] if race_flag.get(o) else "")
    ag["has_header"] = ~ag["ori"].isin(missing_hdr)
    ag.to_parquet(OUT / f"agency_{year}.parquet", index=False)

    sm = pd.DataFrame([(year, s, m, o, v) for (s, m, o), v in state_month.items()],
                      columns=["year", "ori_state", "month", "offense", "arrests"])
    sm.to_parquet(OUT / f"state_month_{year}.parquet", index=False)
    tr = pd.DataFrame([(year, o, off, k) for (o, off), k in truncated.items()],
                      columns=["year", "ori", "offense", "truncated_records"])
    tr.to_parquet(OUT / f"truncated_{year}.parquet", index=False)
    info = {"year": year, "source_file": src, "agencies": len(agencies), "agencies_with_data": len(months),
            "detail_rows": len(det), "bad_lines": bad, "federal_lines_skipped": federal,
            "wide_records": dict(wide), "truncated_records": int(sum(truncated.values())),
            "unreadable_records": dict(unreadable), "raw_offense_codes": dict(sorted(raw_codes.items())),
            "seconds": round(time.time() - t0, 1)}
    (OUT / f"codes_{year}.json").write_text(json.dumps(info, indent=1))
    return (f"{year}: {len(agencies)} agencies, {len(det)} rows, bad={bad}, federal={federal}, "
            f"wide={sum(wide.values())}, truncated={info['truncated_records']}, "
            f"unreadable={sum(unreadable.values())}, {info['seconds']}s")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    if "--workers" in sys.argv:
        args = [a for a in args if a != str(workers)]
    y0 = int(args[0]) if args else 2000
    y1 = int(args[1]) if len(args) > 1 else 2025
    years = [y for y in range(y0, y1 + 1) if (RAW / f"asr-{y}.zip").exists()]
    with Pool(min(workers, len(years))) as p:
        for msg in p.imap_unordered(parse_year, years):
            print(msg, flush=True)
