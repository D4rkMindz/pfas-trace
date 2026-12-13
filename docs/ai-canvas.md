# DSPRO1/2 AI Project Canvas

Autumn 2026

## Project Information

| | |
|---|---|
| **Project Name:** | PFAS trace |
| **Team Members:** | Björn Pfoster |

## Strategic Planning Tool

### Box 1: Problem & Stakeholders

- **User:** French water and environment authorities that plan PFAS monitoring.
- **Problem:** single measurements hardly show where PFAS comes from, and samples are taken where authorities and operators choose.
- **Decision:** where to place the next PFAS sampling effort.
- **Main outcome:** identify the industrial source sectors that explain high PFAS levels, so monitoring can be prioritised near them.

### Box 2: Context & Project Type

- **Type:** Research (truth-seeking).
- **Research question:** can proximity to different industrial sectors explain spatial variation in PFAS concentrations and composition in French environmental measurements?
- **Deliverable:** an honestly validated estimate of how much variation proximity explains, plus a reproducible pipeline.
- **Context:** builds on the PFAS Data Hub [1] and the Forever Pollution Project [2]. Results describe association, not causation.

### Box 3: Describe the Data

- **Source:** external, public PDH export `full.parquet` [1], 1'322'273 records. French subset: 1'092'682 measurements and 1'538 source sites.
- **Derived tables** in the 26H.DENG BigQuery warehouse: feature table (734'236 measurements, 80 features) and facility tokens (32 nearest facilities within 100 km).
- **Formats:** structured tables plus semi-structured JSON (`pfas_values`, `details`).
- **Completeness:** 32.7% of French measurements have no coordinates and are dropped.
- **Accuracy:** laboratory values; 72.1% of targets are 0; 2.4% of rows are ng/kg next to ng/l; ambiguous station names and coordinates.
- **Timeliness:** samples from 2010 to August 2026, snapshot of 1 November 2026. Panels grow from 12.8 to 36.6 substances, so the share of zeros drops from 99% to 58%.
- **Bias:** sampling is not random; industrial self-evaluations (ICPE) sit next to sources.

### Box 4: ML Approach

- **Family:** supervised regression. The target `log1p(pfas_sum)` is a continuous laboratory value, so labels exist and the level matters.
- **Features:** per source group the distance to the nearest site and site counts within 0--5, 5--25 and 25--50 km, plus sample matrix and year.
- **Hurdle model:** 72% of targets are 0, so one head predicts P(PFAS $>$ 0) and one the level given $>$ 0. Prediction = P $\times$ level.
- **Iteration path:** HistGradientBoosting baseline (R$^2$ 0.14) $\rightarrow$ 1D CNN $\rightarrow$ OptimizedCNN $\rightarrow$ SourceTransformer (attention across source groups) $\rightarrow$ FacilityTransformer (nearest facilities as a set).

### Box 5: ML Pipeline (DSPRO2)

**Collection:** the notebook `00_Download` fetches the PDH snapshot.
**Preparation:** the pipeline keeps French records with coordinates and date, then computes distance and count features per source group with a haversine BallTree. Features are stored as parquet locally or in BigQuery.
**Training:** notebooks 01--05 train the baseline, CNNs and transformers with one shared training loop. Every run logs parameters, metrics and the model to MLflow.
**Evaluation:** a hold-out test set of unseen stations (station-grouped split), compared against the mean dummy and the station-average ceiling.
**Deployment:** the best model gets the champion alias in the MLflow registry at ml.darker.dev (account on request). Its export is stored in the repository for reproducibility. A public UI on pfas.darker.dev will serve the predictions (planned).

### Box 6: Success Definition (DSPRO2)

**Technical metric:** test RMSE on the log scale below 1.50 for unseen stations. For reference: mean dummy 1.75, baseline 1.62, best possible with station-constant features 1.18.
**Stakeholder KPI:** hit rate, the share of truly high-PFAS stations among the 10% of locations the model ranks highest, compared with the share under random selection. It is computed separately per unit so values stay comparable. For water (ng/l), high means above 100 ng/l, the EU drinking water limit[^1]. For sediment, soil and biota (ng/kg) no legal limit exists, so high means above the 90th percentile of the training split.

[^1]: `pfas_sum` covers up to 104 substances and only approximates the EU "sum of 20 PFAS" [4].

### Box 7: Risks & Guardrails

**Risk level:** we classify the use case as limited risk under the EU AI Act [3]. The model makes no decisions about people and is not an Annex III use, but its estimates are published on a public UI.
**Transparency:** pfas.darker.dev labels every value as a model estimate of an association, not a measurement or a cause, and rules out health decisions for a specific water supply or household.
**Bias:** sampling bias (ICPE), regional coverage gaps and overseas territories are documented next to the predictions.
**Privacy:** the data describes places, not people.
**Human in the loop:** every model version is reviewed before it is published, and users can report wrong points.
**Residual risk:** facility names are shown as in PDH with their status (producer, known user, presumptive = unconfirmed) and are never ranked. Presumptive sites can still suffer reputational harm.

### Box 8: Infrastructure (DSPRO2)

**Strategy:** hybrid.
**On-premises:** a self-hosted JupyterHub (note.darker.dev) and MLflow server (ml.darker.dev) run training and tracking. This keeps control over data and models and avoids GPU-hour fees; the workload is small (the feature table takes about 270 MB in memory).
**Cloud:** Google BigQuery serves as the feature warehouse and holds the derived tables of 26H.DENG.
**Development:** a local Docker stack with PostgreSQL, MLflow and SeaweedFS (S3). All settings come from environment variables, so the same notebooks run locally and on the hub.
**Serving:** pfas.darker.dev, also self-hosted.

### Box 9: Costs & Timeline (DSPRO2)

**Costs (estimates):** compute runs on own hardware, so only electricity counts, about CHF 10--30 per month or CHF 40--120 over the semester. BigQuery stays within the free tier (below 1 TB queries per month and 10 GB storage). Labelling costs CHF 0, because the labels are laboratory measurements. The main cost driver is working time.
**Timeline:** DSPRO2 runs from 18 September to 18 December 2026: proposal (02.10.), mid-term presentation (23.10.), data sheet (06.11.), AI canvas (27.11.), report draft (04.12.), final presentation and report (18.12.). A pilot with an authority would add about 6 months.

### Box 10: Team & Next Steps (DSPRO2)

**Roles:** Björn Pfoster is Project Owner and ML Engineer. Coach Safouane El Ghazouali reviews the methodology. Domain knowledge comes from the PDH documentation and [2]; an external domain expert is an open gap.
**First action:** compare all runs in ml.darker.dev on the station-grouped test split, set the champion alias and export the model into the repository. This unblocks pfas.darker.dev and the report draft due 04.12.26.

## References

1. CNRS Humanities & Social Sciences. *PFAS Data Hub (PDH)*. <https://pdh.cnrs.fr>. Full export `full.parquet`, downloaded 1 November 2026. 2026.
2. Cordner, Alissa, and others. "PFAS Contamination in Europe: Generating Knowledge and Mapping Known and Likely Contamination with 'Expert-Reviewed' Data". *Environmental Science & Technology* 58(15), 2024, pp. 6616--6627. DOI [10.1021/acs.est.3c09746](https://doi.org/10.1021/acs.est.3c09746).
3. European Parliament and Council. Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union, L 2024/1689. 2024.
4. European Parliament and Council. Directive (EU) 2020/2184 on the quality of water intended for human consumption. Official Journal of the European Union, L 435, 1--62. 2020.
