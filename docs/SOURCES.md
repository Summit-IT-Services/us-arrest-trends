# Sources

Every downloaded file is logged in `data/raw/manifest.csv` with its URL, the time it was fetched (UTC) and a SHA-256 hash, so each figure can be traced back to the exact file it came from. All sources are public and need no account. No file holds names or other personal details: the FBI and city data are counts.

## FBI Crime Data Explorer: Arrest (ASR) master files, 2000–2025

- Page: https://cde.ucr.cjis.gov/LATEST/webapp/#/pages/downloads (section "Master File Downloads", Arrest Data, "ASR").
- Files: `asr-2000.zip` … `asr-2025.zip` and `asr-help.zip` (record layouts), 27 files, about 1.1 GB, fetched 2026-12-15.
- How they are fetched: `src/collect_fbi.py` calls the same signed-URL endpoint the page's download button uses: `https://cde.ucr.cjis.gov/LATEST/s3/signedurl?key=master_files/asr/asr-{YEAR}.zip`.
- What they hold: monthly arrest counts from every reporting police agency by offense, age band, sex, race (adult and juvenile) and Hispanic origin. These are the FBI's Uniform Crime Reporting Summary arrest data. From 2021 they are converted from the National Incident-Based Reporting System (NIBRS).
- Check: cleaned state totals were compared with the CDE's own published state totals; see `reports/validation_cde.csv` and the CDE responses saved in `data/raw/validation/`.

## U.S. Census Bureau: Population Estimates Program

- 2000–2009: `st-est00int-alldata.csv`, intercensal estimates by state, sex, five-year age group, race and Hispanic origin. https://www2.census.gov/programs-surveys/popest/datasets/2000-2010/intercensal/state/
- 2010–2019: `sc-est2020int-alldata6.csv`, intercensal estimates by state, sex, single year of age, race and Hispanic origin. https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/intercensal/state/asrh/
- 2020–2025: `sc-est2025-alldata6.csv`, Vintage 2025 estimates, same detail. https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/state/asrh/
- The file-layout PDFs for all three are saved next to the data.

## City open-data portals: daily counts, for the full-moon test

`src/collect_daily_cities.py` asks each portal's Socrata API for counts grouped by day, never for individual records.

| City | Dataset | What is counted | Days |
|---|---|---|---|
| New York | NYPD Arrests Data (Historic), `8h9b-rp9u`, and Year to Date, `uip8-fykc` | arrests by day and law category (felony, misdemeanor, violation) | 2006 to Sept 2026 |
| Los Angeles | Arrest Data from 2010 to 2019, `yru6-6re4`, and from 2020 to present, `amvf-fr72` | arrests by day | 2010 to June 2025 |
| Chicago | Crimes – 2001 to Present, `ijzp-q8t2` | reported crimes by day, and whether an arrest was made | 2001 to Dec 2026 |

## Map outlines

- us-atlas 3.0.1, `states-albers-10m.json` (from the U.S. Census Bureau's cartographic boundary files, ISC licence), projected to Albers USA. https://github.com/topojson/us-atlas

## Context cited on the page

- ACLU, "The War on Marijuana in Black and White" (2013, 2010 data) and "A Tale of Two Countries" (2020, 2018 data): Black people 3.73 and 3.64 times as likely to be arrested for marijuana possession.
- Dates on which states legalized adult marijuana possession: public record, listed in `src/race_analysis.py` (`LEGAL`). Check them before citing.
