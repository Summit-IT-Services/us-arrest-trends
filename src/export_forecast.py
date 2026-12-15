"""Forecast model results (reports/forecast/, from src/forecast_model.py) -> reports/dashboard/forecast.js for the dashboard.
Rates stay per 100,000 residents, as in data.js; the page turns them into "N in 1,000"."""
import json, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
F = ROOT / "reports" / "forecast"
S = json.loads((F / "summary.json").read_text(encoding="utf-8"))
d = pd.read_csv(F / "forecast_2030.csv")
r1 = lambda v: None if pd.isna(v) else round(float(v), 1)
rows = [{"group": r.group, "key": r.key, "year": int(r.year), "actual": r1(r.actual), "forecast": r1(r.forecast), "lo": r1(r.lo), "hi": r1(r.hi)}
        for r in d.itertuples()]
out = {"rows": [{k: v for k, v in x.items() if v is not None} for x in rows],
       "series": S["series"], "origins": S["origins"], "chosen": S["chosen"],
       "mape": S["national_mape"], "state_mape": S["state_mape"],
       "boot": {k: {a: round(b, 4) for a, b in v.items()} for k, v in S["bootstrap_vs_naive"].items()},
       "coverage": [round(c["covered"], 2) for c in S["coverage_2018_2024"]]}
(ROOT / "reports" / "dashboard" / "forecast.js").write_text("window.FCM=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
print("wrote forecast.js:", len(out["rows"]), "rows; chosen:", out["chosen"])
