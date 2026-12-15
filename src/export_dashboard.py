"""Write the data and state outlines the dashboard reads (reports/dashboard/data.js and geo.js).

data.js : metrics.parquet packed by column: for every offense key, metric and state, 26 yearly values.
geo.js  : SVG path for every state, from us-atlas 3.0.1 states-albers-10m.json (U.S. Census Bureau
          cartographic boundaries, pre-projected to Albers USA, 975 x 610).
Both are plain scripts (window.ARR / window.GEO) so the page also works when opened from disk.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "dashboard"
FIPS2 = {'01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC',
         '12': 'FL', '13': 'GA', '15': 'HI', '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY',
         '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO', '30': 'MT',
         '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
         '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT',
         '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY'}


def topo_paths(topo):
    """Decode a quantized TopoJSON (us-atlas) into one SVG path string per state."""
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]
    arcs = []
    for arc in topo["arcs"]:
        x = y = 0
        pts = []
        for dx, dy in arc:
            x += dx
            y += dy
            pts.append((x * sx + tx, y * sy + ty))
        arcs.append(pts)

    def ring(idx):
        pts = []
        for i in idx:
            a = arcs[i] if i >= 0 else arcs[~i][::-1]
            pts.extend(a if not pts else a[1:])
        return "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z"

    out = {}
    for g in topo["objects"]["states"]["geometries"]:
        polys = g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]
        d = "".join(ring(r) for poly in polys for r in poly)
        out[FIPS2[g["id"]]] = d
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    topo = json.loads((ROOT / "data/raw/geo/states-albers-10m.json").read_text())
    geo = topo_paths(topo)
    (OUT / "geo.js").write_text("window.GEO=" + json.dumps({"w": 975, "h": 610, "paths": geo}, separators=(",", ":")) + ";\n")

    m = pd.read_parquet(P / "metrics.parquet")
    cat = pd.read_csv(P / "offenses.csv", dtype=str)
    years = list(range(2000, 2026))
    states = sorted(s for s in m.state.unique() if s != "US") + ["US"]
    names = m.drop_duplicates("state").set_index("state").state_name.to_dict()
    groups = ["Violent crime", "Property crime", "Simple assault", "Drug offenses", "DUI and alcohol", "Weapons",
              "Fraud and financial", "Vandalism", "Sex offenses", "Public order", "Family offenses", "Other offenses"]
    keys = [{"k": "ALL", "label": "All offenses", "level": "all"}]
    for g in groups:
        keys.append({"k": g, "label": g, "level": "group"})
        for _, r in cat[cat.offense_group == g].iterrows():
            keys.append({"k": r.offense, "label": r.offense_name, "level": "offense", "group": g})
    metrics = {"arrests": 0, "rate": 0, "rate_white": 0, "rate_black": 0, "rate_aian": 0, "rate_api": 0,
               "rate_hisp": 0, "share_white": 3, "share_black": 3, "share_aian": 3, "share_api": 3, "share_hisp": 3,
               "share_juvenile": 3, "share_male": 3}
    idx = pd.MultiIndex.from_product([states, years], names=["state", "year"])
    data = {}
    for kd in keys:
        sub = m[(m.key == kd["k"]) & (m.level == kd["level"])].set_index(["state", "year"]).reindex(idx)
        data[kd["k"]] = {}
        for col, dec in metrics.items():
            v = sub[col].to_numpy(dtype=float)
            v = np.where(np.isfinite(v), np.round(v, dec), np.nan)
            vals = [None if np.isnan(x) else (int(x) if dec == 0 else float(x)) for x in v]
            data[kd["k"]][col] = vals
    q = m[m.level == "all"].set_index(["state", "year"]).reindex(idx)
    quality = {
        "cov": [None if pd.isna(x) else round(float(x), 3) for x in q.cov_full_year],
        "race": [None if pd.isna(x) else round(float(x), 3) for x in q.race_completeness],
        "eth": [None if pd.isna(x) else round(float(x), 3) for x in q.eth_completeness],
        "agencies": [None if pd.isna(x) else int(x) for x in q.agencies_full_year],
        "pop": [None if pd.isna(x) else int(x) for x in q.census_pop],
        "popshare_white": [None if pd.isna(x) else round(float(x), 3) for x in q.popshare_white],
        "popshare_black": [None if pd.isna(x) else round(float(x), 3) for x in q.popshare_black],
        "popshare_aian": [None if pd.isna(x) else round(float(x), 3) for x in q.popshare_aian],
        "popshare_api": [None if pd.isna(x) else round(float(x), 3) for x in q.popshare_api],
        "pop_hisp_share": [None if pd.isna(x) else round(float(x), 3) for x in (q.pop_hisp / q.census_pop)],
    }
    payload = {"built": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "years": years, "states": states,
               "names": names, "keys": keys, "data": data, "quality": quality,
               "thresholds": {"cov": 0.6, "race": 0.9, "eth": 0.8}}
    txt = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (OUT / "data.js").write_text("window.ARR=" + txt + ";\n")
    print("data.js", f"{len(txt) / 1e6:.2f} MB", "geo.js", f"{(OUT / 'geo.js').stat().st_size / 1e3:.0f} KB",
          len(keys), "offense keys")


if __name__ == "__main__":
    main()
