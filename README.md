# Who Gets Seen?

Code and data for the report `report/main.pdf`.

## Reproduce the numbers, tables and figures

Requirements: Python 3.13 and R 4.3.3.

```bash
pip install -r requirements.txt
Rscript -e 'install.packages(c("dga","LCMCR","coda"))'
```

If that second command gives you issues, try:

```bash
Rscript -e "dir.create(Sys.getenv('R_LIBS_USER'), recursive=TRUE, showWarnings=FALSE); .libPaths(Sys.getenv('R_LIBS_USER')); install.packages(c('dga','LCMCR','coda'), repos='https://cloud.r-project.org')"
```

1. **Check every number (1 minute).** This rebuilds Tables 3, 5, 6, 9, 12 and 13 and Figures 1 and 3, then compares 92 numbers with the report and slides.
   ```bash
   python3 code/results.py
   ```
   The result is in `output/claims_check.csv`. The last line printed should be `92 of 92 checks pass`.
2. **Rerun the estimation (about 13 minutes).** This regenerates everything in `output/` from `data/final/`.
   ```bash
   python3 code/estimate.py
   python3 code/results.py
   ```
3. **Rebuild from the raw data.** First download the raw files (see "Raw data" below).
   ```bash
   python3 code/prepare.py
   python3 code/estimate.py
   python3 code/results.py
   ```

## Files

| Path | What it is |
|---|---|
| `code/prepare.py` | Step 1: raw data → records, record linkage, news coding, capture histories, stratum tables |
| `code/estimate.py` | Step 2: population estimates, Big Four share, sensitivity runs, simulation study |
| `code/estimate.R` | The estimators (independence, Chapman, dga, LCMCR), called by `estimate.py` |
| `code/results.py` | Step 3: report tables and figures, and the number check |
| `report/` | `main.tex`, `refs.bib`, `figures/`, `main.pdf` |
| `work/` | Created by step 2 for posterior draws; not needed for anything else |

**`data/raw/`**: only `worldbank/OGHIST.xlsx` (World Bank income groups) is included.

**`data/labels/`**: hand and LLM-annotator labels.

| File | Contents |
|---|---|
| `actor_alias_hand.csv` | Actor aliases added by hand |
| `actor_alias_table.csv` | Actor aliases from MITRE ATT&CK and MISP |
| `civ_llm_ops.csv` | Operations extracted from Citizen Lab and Amnesty reports |
| `civ_reports_list.csv` | The civil-society reports and their URLs |
| `csis_llm_codes.csv` | Codes for CSIS entries the attribution rules leave undecided |
| `csis_llm_gold.csv` | Blind codes for 50 CSIS entries (Table 7) |
| `domain_channel_hand.csv` | Channel of domains that the rules do not cover |
| `gold_sources_final.csv` | Hand-checked original/derivative label per source |
| `media_gold.csv` | 120 news articles labelled original or derivative |
| `media_row_order.csv` | Fixed row order of news sources, so the cross-validation folds repeat |
| `victim_crosswalk.csv` | Each dataset's victim categories → the five victim types |

**`data/interim/`**: record-level data.

| File | Contents |
|---|---|
| `records.csv` | The 1,608 records after cleaning |
| `link_input.parquet` | The records in the format used for linkage |
| `source_urls.csv` | The 2,748 cited source URLs and their channel |
| `source_machine.csv` | Original/derivative flag per source |
| `cc_status.csv` | Common Crawl result per source (text not included) |
| `pairs_gold_compare.csv` | Human-labelled record pairs |
| `llm_new_pairs.csv` | LLM-labelled record pairs (training only) |
| `pair_universe.csv` | Pairs the scorer is calibrated on |
| `pair_features.parquet` | The 96,046 candidate pairs and their features |
| `pair_scores.parquet` | Match probability per candidate pair |
| `pair_scorer_oof.csv`, `pair_scorer_oof_notext.csv` | Cross-fitted scores on the 118 human pairs, with and without source text |
| `pair_predictions.parquet`, `pair_predictions_splink_run1.parquet` | Splink baseline predictions (Table 6) |
| `media_pred_cues.csv` | Sourcing-cue model predictions for news articles |
| `media_pred.csv` | Word-frequency classifier predictions (Table 7 comparison) |
| `csis_coded_v1.csv` | The CSIS codes tested in Table 7 |

**`data/final/`**: operation-level data.

| File | Contents |
|---|---|
| `clusters_s0.3.csv`, `clusters_s0.5.csv`, `clusters_s0.8.csv` | Record → operation at linkage thresholds 0.3, 0.5 (default) and 0.8 |
| `capture_histories_default.csv` | Per operation: which lists (V, G, C, M) report it, plus its group |
| `capture_histories_strict.csv`, `capture_histories_loose.csv` | The same at thresholds 0.8 and 0.3 |
| `capture_histories_joint.csv` | The same for the 20 imputed versions (`version` column) |
| `no_original_capture_default.csv` | Operations that no list reports as original |
| `estimable_strata_d47.csv` | Which of the 16 groups can be estimated (Table 12) |
| `stratum_tables_default.csv`, `stratum_tables_joint.csv` | Capture-pattern counts given to the estimators |
| `stratum_info_joint.csv` | Observed count per group in each imputed version |

**`output/`**: results.

| File | Contents |
|---|---|
| `flow_table.csv` | Records kept at each scope rule (Table 2) |
| `pair_scorer.json`, `pair_scorer_cv.csv` | Linkage scorer results by threshold (Table 13) |
| `linkage_baselines.csv` | Linkage compared with the baselines (Table 6) |
| `capture_patterns.csv`, `h4_vc_logor.csv` | Capture patterns; vendor–lab odds ratios (Table 4) |
| `simulation_calibrated.csv` | Simulation study (Tables 8–9) |
| `single_run_summary.csv` | Estimators on the default linkage |
| `coverage_by_stratum.csv`, `findings.json` | Coverage and Big Four share (Tables 10–11) |
| `h3_severity.csv` | Overt-operation share |
| `sensitivity.csv` | Sensitivity runs (Figure 3, Table 13) |
| `report_extras.json` | Five-seed linkage results; clustering example |
| `claims_check.csv` | The 92 checked numbers |

## The rest of the code

Each script runs its stages in order. You can also run one stage, for example `python3 code/prepare.py fit`.

`prepare.py`:

| Stage | What it does |
|---|---|
| `cfr` | Downloads the CFR tracker pages |
| `csis` | Splits the CSIS PDF into entries and codes state attribution |
| `scope` | Keeps state-attributed operations that started 2010–2020 |
| `aliases`, `civ` | Builds the actor alias table and the civil-society records |
| `normalize` | Countries, dates, actors, victim type and income group |
| `link_input` | Prepares the records for linkage |
| `domains` | Assigns each cited URL to a list (vendor, government, lab, media) |
| `common_crawl` | Gets archived page text from Common Crawl |
| `enrich` | Attaches the page text to the records |
| `candidates`, `fit` | Builds candidate pairs and trains the pair scorer |
| `cluster`, `impute_linkage` | Groups records into operations; 20 imputed linkages |
| `media`, `media_cues`, `source_labels` | Codes each news article as original or derivative |
| `impute_coding` | 20 imputed versions of the coding |
| `captures`, `tables` | Capture histories and stratum tables |

`estimate.py`:

| Stage | What it does |
|---|---|
| `estimate` | Runs the estimators on the default linkage and the 20 imputed versions |
| `findings` | Big Four share and coverage |
| `h3` | Overt-operation share |
| `sensitivity` | Sensitivity runs |
| `describe` | Capture patterns and odds ratios |
| `simulate` | Simulation study |

## Raw data (step 3 only)

| Source | Get it from | Save as |
|---|---|---|
| EuRepoC 1.3.2 | https://doi.org/10.5281/zenodo.14965395 | `data/raw/eurepoc/eurepoc_global_dataset_1_3.csv` |
| DCID 2.0 | https://drryanmaness.wixsite.com/cyberconflict/cyber-conflict-dataset | `data/raw/dcid/Master_DCID_2.0_Release_public_Sep2022.tab` |
| CSIS Significant Cyber Incidents | https://www.csis.org/programs/strategic-technologies-program/significant-cyber-incidents | `data/raw/csis/csis_significant_cyber_incidents.pdf` (needs `pdftotext`) |
| MITRE ATT&CK | `enterprise-attack/enterprise-attack.json` at https://github.com/mitre/cti | `data/raw/actors/enterprise-attack.json` |
| MISP threat actors | `clusters/threat-actor.json` at https://github.com/MISP/misp-galaxy | `data/raw/actors/misp-threat-actor.json` |
| CFR tracker, Common Crawl text | downloaded by `prepare.py` | `data/raw/cfr/`, `data/raw/cc/` |

The raw files, archived article text and free-text incident descriptions are not included for copyright and licence reasons. The text columns were removed from the CSV files.
