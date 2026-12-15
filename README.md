# US arrest trends by state and race, 2000 to 2025

**Live dashboard: https://summit-it-services.github.io/us-arrest-trends/**

Twenty-six years of FBI arrest counts for every US state, joined to Census population, cleaned and turned into arrest rates by offense, race and ethnicity, sex and age group. The dashboard shows them on a 3D map you can play through time. It also checks 13 common claims about race and arrests against the data, forecasts rates to 2030 with a backtested model, and tests whether a full moon brings more crime, using 17 million daily city records.

Every figure is a count of arrests, not of people or of crimes, and no record names a person.

## What the data shows

Figures are for 2023 to 2025 unless a year is given. "20 in 1,000" means 20 arrests a year for every 1,000 residents.

| Group | Arrests a year per 1,000 residents | Compared with white residents of the same area |
|---|---|---|
| White | 20 | 1.0 |
| Black | 51 | 2.6 times |
| American Indian (outside Alaska) | 67 | 3.4 times |
| Alaska Native (Alaska) | 77 | 3.5 times |
| Asian or Pacific Islander | 6 | 0.31 times |
| Hispanic, any race | 22 | about the same as non-Hispanic residents |

- Arrests per person fell by more than half, from 52 to 22 in 1,000 between 2000 and 2025.
- The Black–white gap narrowed from 3.0 times in 2000 to 2.2 times in 2020, and has widened every year since, to 2.6 times in 2025.
- The gap is now wider for serious crimes that victims report (4.0 times) than for offenses police mostly find themselves (2.6 times). Drugs no longer explain most of it.
- Marijuana legalization cut possession arrests by about 80% for both Black and white residents and narrowed the gap by about a quarter. It did not close it.
- States with more Black residents have narrower gaps, not wider ones: the widest are in Iowa and Nebraska.
- The forecast for 2030: rates fall about 11% for Black and white residents and 5–8% for American Indian, Alaska Native and Asian residents, and the Black–white gap stays at about 2.6 times. The model (boosted trees averaged with "next year looks like this year") beat that simple rule on 15 years of backtests, by a small margin that held up under resampling.
- No full-moon effect: 12 tests across New York, Los Angeles and Chicago, none significant, with effects from −1.2% to +0.1%.

The dashboard lists all 13 claims with a verdict and the numbers behind each one.

## Data

| Source | What it gives | Years |
|---|---|---|
| FBI Crime Data Explorer, Arrest (ASR) master files | Monthly arrests by agency, offense, age, sex, race and ethnicity | 2000 to 2025 |
| US Census Bureau population estimates | State population by age, sex, race and Hispanic origin | 2000 to 2025 |
| NYC, Los Angeles and Chicago open-data portals | Daily arrest and crime counts, for the full-moon test | 2001 to 2026 (varies by city) |
| us-atlas 3.0.1 | State outlines | |

[docs/SOURCES.md](docs/SOURCES.md) has every download link. [docs/METHODOLOGY.md](docs/METHODOLOGY.md) has the parsing, coverage rules, rate formulas, the forecast backtest and the full-moon models.

**Limits worth knowing:**
- Agencies report to the FBI voluntarily. Rates use only agencies that reported all 12 months, divided by the population they serve. A state-year is hidden when those agencies serve under 60% of residents.
- Police record race in four groups and Hispanic origin separately, and ethnicity has only been recorded widely since 2017.
- For American Indian and Alaska Native residents, only non-Hispanic residents are counted. The Census now counts 4.7 million Hispanic people of Indigenous Latin American origin in this group, and police rarely record them as American Indian.

## Run it

Python 3.11 or later.

```bash
python -m venv .venv && .venv/Scripts/activate      # source .venv/bin/activate on macOS and Linux
pip install -r requirements.txt
```

The cleaned tables are already in `data/processed`, so the analysis steps run straight away:

```bash
python src/metrics.py            # rates by state, year, offense and race, with quality flags
python src/race_analysis.py      # claims, group profiles, first forecasts -> reports/race/
python src/forecast_model.py     # forecast model backtest and 2030 forecast -> reports/forecast/
python src/export_forecast.py    # forecast -> reports/dashboard/forecast.js
python src/export_dashboard.py   # dashboard data -> reports/dashboard/
python src/export_people.py      # race, sex and age filters + offense breakdown -> reports/dashboard/people/
```

Rebuilding everything from the original sources downloads about 1.1 GB:

```bash
python src/collect_fbi.py && python src/collect_census.py
python src/parse_asr.py && python src/build_dataset.py && python src/metrics.py
python src/validate_cde.py       # state totals match the FBI's own figures within about 1%
python src/export_dashboard.py && python src/export_people.py && python src/race_analysis.py
python src/forecast_model.py && python src/export_forecast.py
python src/collect_daily_cities.py && python src/full_moon.py
```

Open `reports/dashboard/index.html` through any local web server, for example `python -m http.server -d reports/dashboard`.

## Layout

```
src/                 collection, parsing, cleaning, metrics, analysis
data/processed/      cleaned tables (parquet): state-year-offense counts, population, coverage, metrics
reports/dashboard/   the interactive dashboard (static HTML, d3 and three.js)
reports/race/        claim tests, offense profiles, first forecasts (CSV)
reports/forecast/    forecast model: backtests by model, group and horizon, bias, 2030 forecast, feature importance
reports/moon/        full-moon results by lunar day
docs/                sources and methodology
```
