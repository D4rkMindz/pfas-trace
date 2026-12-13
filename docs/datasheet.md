# Dataset Datasheet

**Course:** DSPRO2 HS26

| | |
|---|---|
| **Project Name:** | PFAS trace |
| **Student Names:** | Björn Pfoster |
| **Date:** | 13 December 2026 |
| **GitHub Repository:** | <https://github.com/D4rkMindz/pfas-trace> |

## Dataset Overview

- **Official Name:** PFAS Data Hub (PDH), full export `full.parquet`. We use the French subset.
- **Owner / Contact:** CNRS Humanities & Social Sciences, PFAS Data Hub (PDH) / `pdh.cnrs@proton.me`
- **Short Description:** PDH merges European PFAS measurements with the locations of potential PFAS sources. Our French subset holds concentrations from environmental samples plus the locations of PFAS producers, known PFAS users and presumptive sites such as airports or waste sites.
- **Version & Date:** PDH publishes no version numbers, so we pin the version by it's latest sample.
  - Raw: downloaded 1 November 2026, latest sample 31 August 2026
  - Features: built 16 October 2026
- **Reference:** <https://pdh.cnrs.fr>. Processing: <https://pdh.cnrs.fr/en/data_doc/>. Original Forever Pollution Project method: Cordner et al. (2024), *Environmental Science & Technology*, DOI [10.1021/acs.est.3c09746](https://doi.org/10.1021/acs.est.3c09746).

## Motivation and Intended Use

- **Primary Purpose:** The CNRS started PDH in January 2024. It builds on the Forever Pollution Project, an investigation by 16 European newsrooms, and maps PFAS contamination with published raw data and processing code. PDH did not build the dataset for machine learning.
- **Intended Use:** The pfas-trace project aims to train a supervised regression that predicts `log1p(pfas_sum)` per measurement from the distance to, and the number of, surrounding PFAS source groups. This serves the projects research question: can proximity to industrial sectors explain spatial variation in PFAS concentrations and composition in France? The column `pfas_values` also supports per-substance targets for the composition part.
- **Out-of-Scope Use:** Not suitable for
  1. naming or ranking companies as polluters. PDH defines presumptive sites as sites where testing has not confirmed PFAS.
  2. causal claims. Proximity captures association and ignores hydrology and emission pathways.
  3. health or safety decisions about a specific water supply, household or person.
  4. regulatory checks or transfer to other countries. The target mixes matrices and the training data covers France.

## Composition and Coverage

- **Data Types:** Structured (tabular), with semi-structured JSON in `pfas_values` and `details`.
- **Population:** Environmental samples taken in France, including overseas territories, and potential source sites. The French subset holds 5 production sites of 4 operators, 27 known user records and 1'506 presumptive sites. The data describes places, and people are not a target of it.
- **Dataset Size:**
  - Raw export: 1'322'273 records, 21 columns
  - France: 1'094'220 records, of which 1'092'682 measurements and 1'538 source records
  - Substance results: 25'712'660 across 180 substances, 28.9 per measurement on average
  - Feature set: 734'236 measurements, 87 columns (80 features, 1 target, 6 identifiers)
  - Time span of the feature set: 4 January 2010 to 31 August 2026

  Table 1 shows the feature set per sample matrix. Groundwater reports 91.2% zeros, wastewater 33.6%.

  | **Matrix** | **Rows** | **Zeros** | **Median** | **P99** | **Unit** |
  |:--|--:|--:|--:|--:|--:|
  | Surface water | 339'545 | 53.5% | 0 | 690 | ng/l |
  | Groundwater | 318'041 | 91.2% | 0 | 148 | ng/l |
  | Drinking water | 46'792 | 87.9% | 0 | 139 | ng/l |
  | Sediment | 13'602 | 80.3% | 0 | 55'989 | ng/kg dw (98%) |
  | Wastewater | 12'017 | 33.6% | 82 | 48'840 | ng/l |
  | Biota | 3'184 | 30.4% | 960 | 42'317 | ng/kg fw |
  | Other (4 matrices) | 1'055 | | | | mixed |

  *Table 1: Feature set per matrix, statistics of `pfas_sum`*

- **Known Gaps / Imbalances:**
  1. **Missing coordinates:** 358'304 French measurements (32.7%) have no coordinates, and 355'985 of them come from the tap water dataset `france_eaurob`. Dropping them cuts groundwater by 221'009, drinking water by 69'006, surface water by 59'533 and all other matrices by 8'756 measurements.
  2. **Temporal:** Rows per year grow from 15'229 (2010) to 114'495 (2024), and 2026 ends in August. Source sites carry no dates, so the features cannot reflect when a site opened or closed.
  3. **Source imbalance:** 5 production sites stand against 1'506 presumptive sites. The median measurement lies 160 km from a producer, so most producer counts equal 0. The smallest presumptive group has 5 firefighting sites.
  4. **Sampling bias:** Authorities and operators choose where to sample. The 32'404 rows of `France - ICPE` come from industrial self-evaluations and sit next to a source. A location without samples tells you nothing about its contamination.
  5. **Geographic:** 12'387 rows (1.7%) lie outside metropolitan France.
  6. **Substances:** Panels range from 1 to 104 substances per record. Fluorinated pesticides such as Diflufenican and Norflurazon lead the result counts, while agriculture has no source group.

## Sources and Collection

- **Provenance:** Third-party public data, compiled by PDH from authorities, NGOs, journalists and scientific papers. The feature set draws on six measurement datasets:
  - `france_eaurob`: 404'677 rows, Ministry of Health tap water monitoring
  - `france_naiades`: 337'371 rows, national surface water portal
  - `france_ades`: 316'245 rows, national groundwater portal
  - `France - ICPE`: 32'404 rows, regional authorities, industrial self-evaluations
  - `Rhine Aquifer`: 1'012 rows, Aprona
  - `Others`: 2'431 rows

  Source sites come from E-PRTR and EEA wastewater registers, OurAirports and manual open-source compilations of the Forever Pollution Project.
- **Collection Method:** Two stages.
  1. **PDH:** extracts each source (API, download, freedom-of-information requests, OSINT), normalises it and merges everything into `full.parquet`. PDH refreshes dynamic datasets every 30 days.
  2. **We:** download <https://pdh.cnrs.fr/download/full.parquet> into `data/export.parquet` with the notebook `00_Download.ipynb`.
- **Jurisdictions:** French authorities and organisations collected the samples in France and its overseas territories. We process the snapshot on local machines in Switzerland.

## Labels and Targets

- **Target Definition:** Continuous regression target `pfas_sum`, the sum of all substance concentrations above the detection or quantification limit of a sample. We train on `log1p(pfas_sum)` because of the skew.
- **Labeling Process:** Labels are laboratory measurements and no human annotation is involved. PDH converts values to parts per billion and stores results below a limit in `less_than`, so they do not add to the sum. PDH discards results flagged below a limit without a number. A value of 0 therefore means that no substance of that panel exceeded its limit, so the sample can still contain PFAS.
- **Quality Control:**
  - **PDH:** publishes raw data and code and accepts error reports, but describes no formal validation. For `France - ICPE` it warns: "there are data problems".
  - **Recalculation:** We recomputed `pfas_sum` from `pfas_values` on a random sample of 50'000 records and matched 100%.
  - **Range checks:** We found 0 negative values and 0 unparseable dates. All 1'538 source sites have coordinates.
  - **Spot check:** The 10 largest values all come from `France - ICPE` industrial discharge points. We treat them as real signal and keep them.

## Quality Assessment (Data Audit)

- **Preprocessing Steps:** Figure 1 shows the pipeline.
  1. Filter to `country == "France"`.
  2. Drop measurements without coordinates (358'304) or date (1680). This keeps 67.3% of them.
  3. Compute 4 features per source group with a haversine `BallTree`: distance to the nearest site and site counts within 0--5, 5--25 and 25--50 km. Tier 1 covers producers, known users and all presumptive sites. Tier 2 splits presumptive sites into 17 groups by `sector`, with `type` as fallback.
  4. Downcast numeric columns (499 MB to 270 MB in memory) and write `features.parquet`.

  ![Pipeline from export to training](midterm/Pipeline.png)

> **Figure 1:** Pipeline from export to training. Tier 2 shows 10 of the 17 groups. The 0.15% refers to all 1'680 undated French records, of which 1'538 are source sites without dates by definition.

- **Initial Audit Findings:**
  - **Outliers:** 72.1% of targets equal 0, the 99th percentile is 1'640 and the maximum is 509'000'000 ng/l at an industrial discharge. We keep these values and compress them with `log1p`.
  - **Mixed units:** 17'531 rows (2.4%) report ng/kg and share a target with ng/l. `features.parquet` carries neither `matrix` nor `unit`, so the model cannot separate them. Next step: add both columns or filter to water.
  - **Duplicates:** The raw file has 0 exact duplicates. The feature set has 8'690 exact copies and 33'438 repeated station-date pairs, since it drops `matrix` and `pfas_values`. The pipeline keeps them for now.
  - **Station identity:** 6'952 coordinates carry more than one station name, 252 names map to several coordinates and 1'012 rows share the name "Sampling location". We split by name, so 25.5% of test rows share coordinates with a training row and therefore have identical features. The baseline result (RMSE 1.618 against 1.749 for the mean, $R^2$ 0.145, log scale) may overestimate performance. Next step: group the split by coordinates.
  - **Data drift:** The share of zeros falls from 99% (2010) to 58% (2026) while the mean panel grows from 12.8 to 36.6 substances. Testing more substances can explain part of this shift, and the model sees neither date nor panel size.
  - **Distances:** Overseas rows reach 8'977 km to the nearest producer, against 564 km in metropolitan France.
- **Quality Dimensions:**
  - **Completeness:** 67.1% of French measurements survive cleaning. Feature columns hold no missing values. `city` is empty on 46.2% of feature rows, and the model does not use it.
  - **Accuracy:** We trust values as reported and have no external ground truth. PDH places tap water samples at the centroid of their distribution zone, so these coordinates are approximate.
  - **Consistency:** PDH enforces one schema and converts to parts per billion. Matrices, units, panels and station names still differ between datasets.
  - **Timeliness:** Measurements run until August 2026. The snapshot stays frozen at 1 November 2026, while upstream keeps changing. Source sites have no timestamps.

## Legal, Ethical, and Governance

- **Sensitive Data:** The dataset holds no special-category data and no health records. Location data describes sampling points and sites, and `name` holds station, company and site names. A company name next to the label "Presumptive" carries a reputational risk, since testing has not confirmed PFAS at these sites.
  **Mitigations**:
  - the model excludes identifiers, and we use `name` for splitting only
  - we report results per source group and do not rank companies
  - `data/` is git-ignored, so the repository publishes neither raw data nor features
- **Compliance:** **nFADP and GDPR:** both protect natural persons and not companies, so they apply only where a name identifies a person, for example a sole proprietor. We treat such rows as personal data and do not publish them.
  **EU AI Act:** We assess the project as a minimal-risk research prototype that makes no decisions about people. Article 2(6) excludes systems built for the sole purpose of scientific research. Use as a safety component in water supply management would fall under Annex III (high risk) and needs a new assessment. We made this assessment ourselves, without legal review.
- **Consent & Licensing:** The data involves no human subjects, so consent does not apply. PDH states no licence on its pages (checked 1 November 2026). `france_eaurob` uses Licence Ouverte 2.0 and the Naiades portal uses etalab-2.0, which together cover 52% of the feature rows and require attribution. We could not confirm a licence for ADES, ICPE and the remaining sources. We therefore use the data for **academic purposes only** (HSLU DSPRO2), cite PDH and its sources and do **not** redistribute the data. Any release of derived data needs written confirmation from PDH first. The code is proprietary for now.

## Dataset Structure and Schema

- **File Formats:** Apache Parquet, with JSON strings in `pfas_values` and `details`.
- **Directory Layout:** The folder `data/` is flat and git-ignored.
  - `export.parquet`: raw PDH snapshot
  - `features.parquet`: model input
  - `extract.*.parquet`: caches of the exploration notebooks

  Code lives in `notebooks/preprocessing/` and `src/pfas_trace/transform.py`.
- **Schema Summary:** `export.parquet` holds measurements and source sites in one table, separated by `category`. Each row of `features.parquet` is one measurement. Source sites only feed the feature calculation, and no foreign key links the two. Tables 2 and 3 list the columns.

  | **Group** | **Columns** |
  |:--|:--|
  | Classification | `category`, `type`, `sector` |
  | Location | `lat`, `lon`, `name`, `city`, `country` |
  | Lineage | `source_type`, `data_collection_method`, `source_text`, `source_url`, `dataset_id`, `dataset_name` |
  | Measurement | `pfas_values`, `unit`, `pfas_sum`, `matrix`, `date`, `year` |
  | Other | `details` |

  *Table 2: Columns of `export.parquet` (21)*

  | **Group** | **Columns** |
  |:--|:--|
  | Identifiers (8) | `date`, `lat`, `lon`, `name`, `city`, `matrix`, `type`, `unit` |
  | Target (1) | `pfas_sum` |
  | Features (80) | 20 source groups $\times$ 4: `<group>_distance_min`, `<group>_count_0_5km`, `<group>_count_5_25km`, `<group>_count_25_50km` |
  | Tier 1 groups (3) | `producer`, `user`, `presumptive` |
  | Tier 2 groups (17) | airports, military sites, firefighting, waste management, hazardous and non-hazardous waste, sewerage, industrial sites, textile finishing, metal treatment, fabricated metal, pulp and paper, paper articles, plastics, rubber and plastic products, organic chemicals, refined petroleum |

  *Table 3: Columns of `features.parquet` (86)*

- **Units & Encodings:**
  - Concentrations in parts per billion: ng/l for water, ng/kg for solids and biota (`dw` = dry weight, `fw` = fresh weight)
  - Distances in km, haversine with an Earth radius of 6371.0088 km
  - Coordinates in decimal degrees, stored as `float32` in the feature set
  - Counts are integers stored as `float32`
  - Dates in ISO 8601 with day precision and no timezone
  - Categories stay plain strings. Tier 2 group names become lowercase `snake_case` prefixes
