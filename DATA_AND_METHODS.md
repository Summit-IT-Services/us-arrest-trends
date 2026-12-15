# How the numbers in this video were made

This video checks one question against the FBI's own arrest records: when crime clips on social media keep showing Black suspects, what do 26 years of national data actually say?

This page explains where every number came from, how it was calculated, and what the data cannot tell you. The code and the full technical method are public:

- Interactive site: https://summit-it-services.github.io/us-arrest-trends/
- Code and data pipeline: https://github.com/Summit-IT-Services/us-arrest-trends
- Full technical method: `docs/METHODOLOGY.md` and `docs/SOURCES.md` in that repository

## 1. Where the data came from

| Source | What it gives | Years |
|---|---|---|
| FBI Crime Data Explorer, Arrest (ASR) master files | Monthly arrest counts from every police agency that reports, by offense, age, sex, race and Hispanic origin | 2000–2025 |
| U.S. Census Bureau, Population Estimates Program | Residents of each state by age, sex, race and Hispanic origin | 2000–2025 |

- **Download:** 27 files, about 1.1 GB, fetched from the FBI's public download page on 15 December 2026. Each file's address, download time and SHA-256 fingerprint are logged in the repository, so anyone can check that the data hasn't been changed.
- **Privacy:** none of the data names anyone. The FBI files are counts, not records of people.

## 2. Turning raw files into arrest rates

1. **Reading the files.** Each year is a fixed-width text file with one line per agency, offense and month. The FBI changed its offense codes and record widths several times between 2000 and 2025; the parser handles each version. Federal agencies use a different ID layout, so they are skipped and counted separately.
2. **Only full-year reporters.** An agency counts in a year only if it reported all 12 months. In 2025 that is 14,243 agencies; in 2000 it was 9,917. In total, 319,991 agency-years.
3. **Scaling to the people covered.** Not every agency reports, so arrests are divided by the population those agencies serve, not by the whole state. In 2025, full-year reporters served 92% of US residents.
4. **Rate.** Arrests a year for every 1,000 residents of that group.
5. **Race.** This uses race as police recorded it. When some arrests have no race recorded, the recorded ones are scaled up to the total. The FBI counts most Hispanic people as white, so Hispanic figures are compared separately (section 3).
6. **Checked against the FBI.** The state totals match the FBI's own published figures within about 1%, and some offenses match exactly.

## 3. The five claims, tested

The video takes five things a social feed kept saying and tests each one the same simple way: if the claim were true, what would the numbers have to show? Then it checks.

| # | Claim | If it were true, the numbers would show | What they show | Verdict |
|---|---|---|---|---|
| 1 | Black Americans get arrested more | a higher arrest rate for Black Americans | 2.6 times the white rate in 2025, higher for all 27 offense types | True |
| 2 | That's all police bias | the biggest gap where police decide whom to stop (drugs, loitering), a smaller one where victims call the police (murder, robbery) | the opposite: 2.6 times where police decide, 4.0 times where victims report | Not the whole story: bias can be part of it but cannot explain all of it |
| 3 | This is who commits crime in America | most Black Americans in the arrest numbers, and most arrests of Black Americans | at least 948 of every 1,000 Black Americans were not arrested in 2025; 64.5% of arrests were of white Americans, 31.2% of Black Americans | False, as the feed put it |
| 4 | The clips show you the real picture | the groups with the highest arrest rates are the ones shown most | the highest rates are American Indian and Alaska Native (67 and 77 per 1,000), rarely shown; New York TV news showed 75% Black suspects against about half of arrests | False |
| 5 | It's only getting worse | rising arrest rates | down from 51.8 to 22.0 per 1,000 since 2000 (−58%) | False |

The reel tests one claim, "Black Americans commit most of the crime in America", with the first and third tests: the rate is higher (true), but most arrests are not of Black Americans (64.5% white, 31.2% Black), so the claim as stated is false.

## 4. How each finding was calculated

- **Black/white gap ("2.6 times"):** the Black arrest rate divided by the white rate. In 2025 that was 51.6 against 19.6 per 1,000, a ratio of 2.63.
- **"Today" for single offenses:** to keep small numbers steady, the offense figures (robbery 8 times, murder almost 8 times) pool 2023–2025.
- **Crimes victims report vs crimes police find.** The 27 offense types were sorted into two groups:
  - usually reported by victims: murder, rape, robbery, aggravated assault, burglary, car theft;
  - usually found by police: drugs, disorderly conduct, vagrancy, drunkenness, liquor laws, gambling, curfew, prostitution, weapons.

  The gap is 4.0 times for the first group and 2.6 for the second.
- **Is the gap shrinking?** A straight-line fit through the national ratio from 2000 to 2019 falls by about 0.03 a year (p < 0.0001). Neighbouring years are not independent, so treat the p-value as a description of a steady decline rather than a strict test. The ratio was 3.03 in 2000, 2.22 in 2020 and 2.64 in 2025.
- **Under-18s:** the child population is estimated as ages 0–14 plus three fifths of ages 15–19. The gap among under-18s went from 1.91 in 2000 to 2.94 in 2025.
- **American Indian and Alaska Native:** the FBI and the Census use one shared category, so it is split by place: Alaska Native means the category in Alaska, American Indian means it everywhere else. Only non-Hispanic residents are counted, because police rarely record Hispanic people of Indigenous Latin American origin under this category.
- **Hispanic:** compared with non-Hispanic residents, using only states where ethnicity was recorded for at least 80% of arrests (mostly 2017 onward; home to 87% of Hispanic residents), 2023–2025. The result is about the same: 22.4 against 22.1 arrests a year per 1,000 (1.01 times). (Against the white rate it is 1.12 times, but police record most Hispanic people as white, so that comparison is not used.)
- **Share of arrests:** each group's share of arrests that had a race recorded, for 2025 (64.5% white and 31.2% Black overall; Black 56.8% of murder arrests and 57.4% of robbery arrests).

## 5. The 2030 forecast

- **Series:** 738 arrest-rate series (5 groups × 4 offense groups, national and every state with good data).
- **Models tested:** seven, from "same as last year" and a straight trend line up to machine-learning models trained on every series together.
- **The test:** standing in each year from 2010 to 2024, using only what was known then, each model forecast 1 to 5 years ahead, and was scored against what actually happened (60,705 forecasts in all).
- **Result:** "same as last year" missed by 20.2% on average nationally. The chosen model, an average of "same as last year" and a boosted-tree model, missed by 19.3%. That gain is small but it held up when the test years were resampled 5,000 times. The trend line did worse, at 22.5%.
- **Forecast for 2030, all offenses:**
  - Black and white: about 11% lower;
  - Asian, American Indian and Alaska Native: 5–8% lower.

  The Black/white ratio stays about 2.6. The likely ranges are wide, so the forecast shows direction, not a promise.

## 6. Every number in the video

**From our analysis of FBI and Census data:**

| Said in the video | Figure |
|---|---|
| Every arrest since 2000, every state, every year | 26 years; 14,243 full-year agencies in 2025 |
| About 52 arrests a year per 1,000 Black Americans (2025) | 51.6 (white: 19.6) |
| 2.6 times | 2.63 |
| Higher for every offense type | 27 of 27 |
| Robbery 8 times, murder almost 8 times | 8.05, 7.80 (2023–2025) |
| About 14% of the country | 14.4% |
| 57% of murder and 57% of robbery arrests | 56.8%, 57.4% (2025) |
| Gap 3 → 2.2 (2000–2020), back to 2.6 | 3.03, 2.22, 2.64 |
| Under-18s: under 2 times to almost 3 | 1.91 → 2.94 |
| At least 948 of every 1,000 Black Americans not arrested that year | 1,000 − 51.6; arrests count events, so one person can be arrested more than once |
| Murder: about 14 arrests per 100,000 Black residents (white 1.8) | 14.0 vs 1.8 (2023–2025) |
| 64% of all arrests white, 31% Black | 64.5%, 31.2% (2025) |
| 89% of murder arrests are men; about 4 in 10 aged 15–24 | 89.0%, 39.4% (2025) |
| South Dakota: American Indians 13 times the white rate | 13.07 |
| Asian or Pacific Islander: about 6 per 1,000, a third of the white rate, lowest on 24 of 27 offenses | 6.3; 0.31; 24 of 27 |
| Hispanic Americans: about 22 per 1,000, the same as everyone else | 22.4 vs 22.1 (1.01 times, 2023–2025) |
| Arrest rate down more than half since 2000 | 51.8 → 22.0 per 1,000 (−58%) |
| Black arrest rate down 60% | 130.4 → 51.7 per 1,000 |
| Youth arrests down more than 80% | 798 → 137 per 100,000 (−83%) |
| Matches the FBI's totals within about 1% | state-by-state check |

**From outside sources:**

| Said in the video | Source |
|---|---|
| Black Americans about 8 times as likely to be killed | Bureau of Justice Statistics, *Homicide Victimization in the United States, 2024* (NCJ 311147): 18.3 vs 2.2 per 100,000 |
| About 9 in 10 Black victims killed by Black offenders; about 8 in 10 white victims by white offenders | FBI Expanded Homicide Data 2019, Table 6 (single victim, single offender, offender race known): 90.5% and 80.7%. 2019 is the last year the FBI published this table |
| NYC TV news showed 75% Black suspects; arrests for the same crimes about half | Color of Change and Media Matters, *Not To Be Trusted* (2015), NYC late-night news Aug–Dec 2014 vs NYPD arrests (51%) |

**About the case.** These facts come from news reports (AP, NBC News, NY1, CBS New York), not from our data:

- Liang Jie Cai, known as Jacky, was 42.
- He was attacked on 25 November 2026 and died on 4 December.
- A 17-year-old is charged with murder; on 14 December a judge kept his case in adult court.
- Two younger teens face charges in Family Court.
- Prosecutors said there was not enough evidence so far for hate-crime charges.
- Nobody has been convicted.
- The suspects are minors, so they are not named and their faces are not shown.

## 7. What this data cannot tell you

- **Arrests are not crimes, and not people.** One person can be arrested many times, and many crimes never lead to an arrest.
- **Arrests mix behaviour with policing.** A rate reflects how often people offend, but also which crimes get reported, where police patrol and what they prioritise. This data cannot separate those parts. The victim-reported group is the closest it gets.
- **Race is as police recorded it.** Officers record race by sight. Most Hispanic people are recorded as white.
- **Reporting is voluntary.** Coverage dipped when the FBI switched systems in 2021. Tribal and federal police arrests are often missing, which matters most for American Indian figures.
- **No cause is claimed.** The data shows who is arrested and how that changed. It doesn't say why. Statements about why in the video are said as opinion.

## 8. Pictures

The animation, charts and maps are generated in code. Screens of the website are our own. Photos come from Wikimedia Commons under the licences below; they were cropped, darkened and overlaid with text.

| Photo | By | Licence |
|---|---|---|
| [D train](https://commons.wikimedia.org/wiki/File:R68_D_Train_005.jpg) | Kidfly182 | CC BY 4.0 |
| [Vigil portrait](https://commons.wikimedia.org/wiki/File:Community_Candlelight_Vigil_after_the_Killing_of_Jacky_Jie_Cai_Liang_-_Fort_Hamilton_Parkway,_Brooklyn,_New_York_City_-_2026-12-12_-_020.jpg), [sign](https://commons.wikimedia.org/wiki/File:Community_Candlelight_Vigil_after_the_Killing_of_Jacky_Jie_Cai_Liang_-_Fort_Hamilton_Parkway,_Brooklyn,_New_York_City_-_2026-12-12_-_019.jpg), ["We're Jacky"](https://commons.wikimedia.org/wiki/File:Community_Candlelight_Vigil_after_the_Killing_of_Jacky_Jie_Cai_Liang_-_Fort_Hamilton_Parkway,_Brooklyn,_New_York_City_-_2026-12-12_-_003.jpg), [flowers](https://commons.wikimedia.org/wiki/File:Community_Candlelight_Vigil_after_the_Killing_of_Jacky_Jie_Cai_Liang_-_Fort_Hamilton_Parkway,_Brooklyn,_New_York_City_-_2026-12-12_-_017.jpg), [candles](https://commons.wikimedia.org/wiki/File:Community_Candlelight_Vigil_after_the_Killing_of_Jacky_Jie_Cai_Liang_-_Fort_Hamilton_Parkway,_Brooklyn,_New_York_City_-_2026-12-12_-_026.jpg), [chef's coat](https://commons.wikimedia.org/wiki/File:Community_Candlelight_Vigil_after_the_Killing_of_Jacky_Jie_Cai_Liang_-_Fort_Hamilton_Parkway,_Brooklyn,_New_York_City_-_2026-12-12_-_018.jpg) (vigil, 12 Dec 2026) | Yang Li | CC BY-SA 4.0 |
| [March for Justice, 5 Dec 2026](https://commons.wikimedia.org/wiki/File:March_for_Justice_and_Public_Safety_in_memory_of_Jacky_Jie_Cai_Liang_in_New_York_City_on_December_5,_2026_-_042.jpg) | Yang Li | CC BY-SA 4.0 |
| [Fort Hamilton Parkway station](https://commons.wikimedia.org/wiki/File:Ft_Hamilton_Pkwy_(BMT_West_End_Line).JPG) | Harrison Leong | CC BY-SA 3.0 |
| [Kings County Supreme & Family Court](https://commons.wikimedia.org/wiki/File:Kings_County_Supreme_%26_Family_Court_(48228105157).jpg) | Ajay Suresh | CC BY 2.0 |
| [NYPD car](https://commons.wikimedia.org/wiki/File:NYPD_Police_Car_(27720138692).jpg) | Tony Hisgett | CC BY 2.0 |
| [TV camera](https://commons.wikimedia.org/wiki/File:BEN_6181_(7260462758).jpg) | European People's Party | CC BY 2.0 |
| [Badlands, South Dakota](https://commons.wikimedia.org/wiki/File:Badlands_along_South_Dakota_Highway_44_in_Badlands_National_Park,_near_Scenic_Pass,_2009_(1).jpg) | DimiTalen | CC0 |
| [FBI headquarters](https://commons.wikimedia.org/wiki/File:FBI_Headquarters.jpg) | FBI | Public domain |
| [Census Bureau headquarters](https://commons.wikimedia.org/wiki/File:Census_Bureau_headquarters,_Suitland,_Maryland,_2007.jpg) | U.S. Census Bureau | Public domain |

The BJS and FBI tables shown on screen are U.S. government works (public domain).
