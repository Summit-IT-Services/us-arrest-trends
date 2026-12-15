# Methodology

## 1. Parsing the FBI files (`src/parse_asr.py`)

Each year's monthly ASR file is a fixed-width text file of 471-character records: an agency header (record type 00), a monthly header (offense `000`) and one record per offense and month. An offense record holds up to 56 pairs of code and count:
- codes 001–022: male age bands;
- codes 023–044: female age bands;
- codes 045–052: race, adult and juvenile;
- codes 053–056: Hispanic origin.

The parser handles the format changes found across 26 years:
- **Offense codes:** older files spell them `01A`, `18A`, `19A` and so on; 2017+ uses `011`, `181`; 2015 has its own spellings and marker codes `111`/`222`/`333`/`444`.
- **Wide records:** in 2017 and 2018, the drug, prostitution and gambling total records use 12-character pairs, and a few are cut off at 471 bytes.
- **Federal agencies:** state code 98 has 9-character agency IDs that shift every field, so these agencies are skipped and counted.

For each agency and offense, the drug, gambling and prostitution total is the larger of the reported total and the sum of its sub-types.

## 2. Coverage and rates (`src/build_dataset.py`, `src/metrics.py`)

- **Agencies used:** only those that reported all 12 months of the year.
- **Coverage k:** population served by those agencies ÷ Census state population, capped at 1.
- **Rate:** arrests ÷ population served. The page shows it as "1 in N": one arrest a year for every N residents. N is rounded to a whole number: to the nearest 10 above 100, and to two significant figures above 1,000.
- **Race rate:**

  ```
  race rate = race arrests × (all arrests ÷ arrests with race recorded)
              ÷ (Census race population × k)
  ```

  This assumes the reporting agencies serve a population with the state's racial mix.
- **American Indian or Alaska Native:** only non-Hispanic residents are counted in the population. The Census estimates count a fast-growing number of Hispanic people of Indigenous Latin American origin in this group: 0.6 million in 2000, 4.7 million in 2025, now two thirds of it. Police rarely record them as American Indian, so including them made the group's arrest rate look about three times lower than it is, and falling.
- **Hispanic rates:** only state-years where ethnicity was recorded for at least 80% of arrests, mostly 2017 and later.
- **Race, sex and age together** (`src/export_people.py`): the FBI's arrest files count sex by age (single years to 24, then five-year groups) and, separately, race and Hispanic origin split only into under 18 and 18 and over. So the filters combine sex with any age group, and a race with all ages, under 18 or 18 and over, but never a race with a sex or a finer age group: the FBI does not count those. Age groups on the site: under 18, 18–24, then ten-year groups to 64, and 65 and over.
  - Rates: arrests of the group / (Census residents of that group x k) x 100,000, with the same coverage k and state-by-state US sums as every other rate. Census ages are single years from 2010; the 2000–2009 file has only five-year groups, so its 15–19 group is split 3/5 under 18 and 2/5 aged 18–19.
  - A race within an age part: that race's share of the arrests whose race was recorded in that part, times all arrests in the part, so arrests with no race recorded are shared out in proportion (the same as the all-ages race rates). Hispanic: Hispanic / (Hispanic + not Hispanic) the same way; for the US only states that recorded ethnicity for at least 80% of arrests are used.
  - Whole numbers ("How many") are these counts as police reported them, from agencies that reported all twelve months, so they undercount the true total wherever coverage is below 100%.
  - The offense breakdown adds the offenses up for one state and year; runaways and suspicion are left out, as in All offenses, so the offenses add up exactly to All offenses (checked when the files are built).
- **Quality flags:**
  - `cov_ok`: k ≥ 0.60;
  - `race_ok`: race recorded for ≥ 90% of arrests;
  - `eth_ok`: ethnicity recorded for ≥ 80% of arrests.

  The map hatches state-years that fail these checks.
- **"All offenses"** leaves out runaways and suspicion, which are not crimes; the FBI stopped collecting both in 2010.
- **Check:** state totals match the FBI's published figures within about 1%; DUI, larceny and aggravated assault match exactly (`reports/validation_cde.csv`).

## 3. Race analysis (`src/race_analysis.py`)

- **Periods:** "today" is 2023–2025 pooled and "then" is 2000–2002 pooled, so small groups are not one-year noise.
- **American Indian vs Alaska Native:** the FBI has one code for "American Indian or Alaska Native", and so does Census. They are split by place:
  - Alaska Native = the code in Alaska;
  - American Indian = the code in the other 49 states and DC.

  Each is compared with white residents of the same area.
- **Hispanic:** compared with non-Hispanic residents, because police record most Hispanic people as white.
- **Marijuana possession:** the FBI's possession × marijuana category, compared with the ACLU's published ratios.
- **Legalization:**
  - each legalizing state's three years before vs its first three full years after, against never-legal states over the same years;
  - plus a two-way fixed-effects regression on state-years with good data: log rate or log ratio ~ legal + state + year, with standard errors clustered by state.

  With staggered adoption, the fixed-effects estimate is a summary, not a clean causal effect.
- **Discretion test:**
  - "usually reported by victims": murder, rape, robbery, aggravated assault, burglary, motor vehicle theft;
  - "usually found by police": drugs, disorderly conduct, vagrancy, drunkenness, liquor laws, gambling, curfew, prostitution, weapons.
- **Racial threat:** Spearman correlation across states (at least 50,000 Black residents, good data) between Black share of residents and the Black/white ratio, for 2005, 2015 and 2025.
- **Juveniles:** under-18 population estimated as ages 0–14 plus three fifths of ages 15–19.

## 4. Forecast (`src/forecast_model.py`)

- **Series:** 738 arrest-rate series, 2000–2025:
  - 5 groups: white, Black, American Indian, Alaska Native, Asian or Pacific Islander;
  - 4 offense groups: all offenses, violent crime, property crime, drugs;
  - the national series plus every state series with good data (`cov_ok`, `race_ok` and at least 20 arrests a year).
- **What is predicted:** the change in the log rate from the origin year t to t+h, for h = 1 to 5 years, using only what was known in year t. One pooled model covers every series and horizon, so small series borrow strength from large ones.
- **Inputs, all known at t:**
  - the last 1-, 3- and 5-year changes;
  - the distance from the series' own 5-year average, and its year-to-year noise;
  - the level against the national rate, and the gap to the white rate in the same place;
  - the national change for the group, and the change for all races;
  - population size, group, offense and horizon.
- **Methods compared:**

  | Method | What it does |
  |---|---|
  | Same as last year | the rate stays where it is |
  | Recent trend | a straight line through the last 8 years on a log scale |
  | Damped trend (ETS) | exponential smoothing with a trend that fades (national series only) |
  | Pooled linear | Huber regression on the inputs |
  | Pooled boosted trees | gradient-boosted trees on the inputs, absolute-error loss |
  | Boosted, recent years weighted | the same, with a stretch that ended k years before the origin weighted 0.5^(k/3) |
  | Blend | the average of "same as last year" and the boosted trees |

- **Backtest:** rolling origin. From each year 2010–2024, a model is trained only on stretches that had ended by then (t + h ≤ origin), forecasts 1–5 years ahead, and is scored by the average of |forecast ÷ actual − 1| (MAPE): 60,705 origin-horizon rows.

  | Method | National error | State error |
  |---|---|---|
  | Boosted, recent years weighted | 19.1% | 23.7% |
  | Pooled boosted trees | 19.2% | 23.8% |
  | Blend | 19.3% | 24.1% |
  | Same as last year | 20.2% | 25.2% |
  | Pooled linear | 20.2% | 23.5% |
  | Recent trend | 22.5% | 30.6% |
  | Damped trend (ETS) | 23.8% | – |

- **Is the gain real?** The national error of each model minus that of "same as last year", averaged by origin year and resampled 5,000 times over origin years (forecasts made from one origin are correlated):
  - boosted −0.57 points, 95% range −1.95 to +0.97;
  - recent-weighted −0.63, range −2.37 to +1.26;
  - linear +0.38, range −1.01 to +1.71;
  - blend −0.74, range −1.33 to −0.11. Only the blend's range stays below zero.
- **Rule and choice:** a model replaces "same as last year" only if its whole 95% range is below zero and it also does better on the state series. The blend passes both, so it is the forecast. The gain is small. Most of it comes from bias: for target years 2022–2025, "same as last year" forecast 11.7% too high on average and the blend 6.8%.
- **Range:** the 10th–90th percentiles of the blend's backtest errors at each horizon. Checked out of sample (percentiles from the 2010–2017 origins, tested on 2018–2024), an "80%" range held the real value 64%, 59%, 66%, 76% and 87% of the time at 1 to 5 years. The ranges are too narrow, so read them as the least uncertainty there is.
- **2030 forecast, all offenses, arrests a year per 1,000 residents:**

  | Group | 2025 | 2030 | Range | Change |
  |---|---|---|---|---|
  | White | 19.6 | 17.4 | 10.8–22.5 | −11% |
  | Black | 51.6 | 46.0 | 28.6–59.5 | −11% |
  | Asian or Pacific Islander | 6.4 | 5.9 | 3.7–7.6 | −8% |
  | American Indian | 64.9 | 61.4 | 38.2–79.5 | −5% |
  | Alaska Native | 77.7 | 72.2 | 45.0–93.5 | −7% |

  The Black/white ratio is 2.63 in 2025 and 2.64 in the 2030 forecast.
- **Hispanic:** not forecast; the data starts in 2017, too short to test.
- **Earlier version:** `src/race_analysis.py` section 3 compared only the first three methods on the national series; "same as last year" won there (21% error, against 25% for both trend methods).

## 5. Full moon (`src/full_moon.py`)

- **Data:** daily counts for New York (arrests, felony, misdemeanor), Los Angeles (arrests) and Chicago (reported crimes, crimes ending in an arrest).
- **Full moons:** times from the `ephem` library, converted to each city's local date. The full-moon window is that date and the day either side.
- **Model:** quasi-Poisson regression of the daily count with fixed effects for:
  - day of week;
  - every calendar month;
  - federal holidays plus New Year's Eve and Day, July 4, Halloween and Christmas Eve.

  Standard errors are HAC with 7 lags. Moon illumination (0 to 1) is also tested as a continuous measure.
- **Randomization test:** in every lunar month a 3-day window is placed at random, 1,000 times. The p-value is the share of placements with an effect at least as large as the real one.
- **Dropped days:** days with no records (data gaps) and each series' last 30 days.
- **Result:** all 12 tests not significant, with effects from −1.2% to +0.1%.

## Limits that apply everywhere

- Arrests are not crimes and not people: one person can be arrested many times, and many crimes lead to no arrest.
- Arrest rates mix how often people offend with:
  - how often offenses are reported or found;
  - where police patrol;
  - what they prioritise.

  This data cannot separate those parts.
- Reporting to the FBI is voluntary and changed a lot during the NIBRS transition (2021 is thin).
- Tribal and federal police arrests are often missing, which matters most for American Indian figures.
