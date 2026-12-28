# Catcher Defensive Valuation & 2026 ABS Challenge Strategy (2021–2026)

An end-to-end baseball analytics and data engineering pipeline evaluating how MLB catcher defensive value shifts under the 2026 Automated Ball-Strike (ABS) challenge system. Built with Python, DuckDB, dbt, and scikit-learn, the pipeline ingests 1.90 million multi-season Statcast pitches alongside five Baseball Savant leaderboards, normalizes pre-2026 (front_of_plate) vs. 2026 (middle_of_plate_abs) strike-zone geometry, models called-strike framing and ABS challenge expected value (EV), and quantifies staff-context-adjusted blocking and knee-down stance durability.

## Key Empirical Findings (2021–2026)

* **33% Framing Separation Compression Under ABS**: Among qualified catchers (≥ 500 exposure pitches), the 90th-vs.-50th percentile spread in reliability-adjusted framing efficiency fell from an average of 3.05 runs per 1,000 shadow takes across 2021–2025 (peaking at 3.85 in 2025) down to 2.05 runs per 1,000 shadow takes in 2026 as ABS challenges overturn extreme missed borderline calls.
* **Total Defensive Spread Compression**: Composite defensive run separation (90th vs. 50th percentile) compressed from an average of 7.77 runs in 2021–2025 (peaking at 9.14 runs in 2023) to 6.07 runs in 2026, even after accounting for +1.68 runs of 90th-vs.-50th percentile separation created by catcher ABS challenge management.
* **Out-of-Time Called-Strike Model Calibration**: Trained strictly on pre-2025 shadow-zone takes (± 2.5 in from any rulebook edge, n = 255,303 total shadow takes) to prevent temporal leakage, the gradient-boosted baseline called-strike model achieved 0.8693 ROC-AUC, 0.4651 log loss, and 0.1508 Brier score on the 2025 holdout set (n = 43,666 shadow takes). Top 2026 receivers—led by Jose Trevino (+4.63 shrunk runs/1k), Liam Hicks (+4.39), Freddy Fermin (+3.49), Luis Torrens (+3.26), and Brandon Valenzuela (+3.02)—still generate substantial surplus on unchallenged borderline takes.
* **2026 ABS Challenge EV Policy**: Simulating net expected run value (\(\text{EV} = P(\text{overturn}) \times \Delta \text{RE}_{288} - [1 - P(\text{overturn})] \times 0.25\)) across all 12 ball-strike counts shows defensive challenges are net-positive primarily on called balls located ≥ 0.5 to 1.0 in inside the rulebook strike zone (signed_edge_distance_in <= -0.5) in leverage counts (2-0, 3-1, 3-2, 1-2, 2-2).
* **Staff-Context Blocking & Non-Replaceable Defense**: Using 5-fold catcher-grouped (GroupKFold) Ridge regression controlling for staff dirt-ball rate, pitch velocity, reliever share, and season fixed effects across 653 catcher-seasons (OOF weighted vs. unweighted rank Spearman r = 0.973), top blockers such as Brian Serven (+1.35 shrunk OOF residual runs/1k in 2026), Alejandro Kirk (+1.13 in 2026; top-two in 2023, 2025, and 2026), Danny Jansen (+1.08 in 2024), and Adley Rutschman (+1.15 in 2022) maintain steady 90th-vs.-50th percentile separation (0.68 runs/1k in 2026 vs. 0.63 pre-ABS average) because ABS cannot overturn dirt balls or stolen bases.
* **Knee-Down Stance Efficiency & Workload Durability**: Across 2,982 catcher-months, primary knee-down catchers (≥ 75% usage, n = 207 catcher-seasons) averaged +0.894 one-knee framing runs vs. +0.252 for traditional stances (≤ 25%) with faster 2B pop times (1.954s vs. 1.992s), while exhibiting lower within-season receiving fatigue (-1.207 percentage points per 10,000 cumulative pitches caught vs. -2.088 pct pts for traditional crouch setups).

## System Architecture & Data Pipeline

```text
Baseball Savant APIs (Half-Month Statcast CSVs + 5 Catcher Leaderboards, 2021–2026)
        │
        ▼  [scripts/06_ingest_savant.py] — Atomic .part streaming + per-file DuckDB append
┌───────────────────────────────────────────────────────────────────────────────┐
│ DuckDB Storage (data/catcher_eval.duckdb, ~840 MB) — Local Analytics Warehouse  │
│                                                                               │
│  1. raw.* (6 tables)                                                          │
│     ├── raw_statcast_pitches (1,904,887 rows)                                 │
│     └── raw_catcher_framing, raw_catcher_blocking (653), raw_catcher_stance   │
│         (295), raw_catcher_poptime (613), raw_abs_challenges (107)            │
│                                                                               │
│  2. main_staging.* (2 views — models/staging/)                                │
│     ├── stg_statcast_pitches (typed keys, zone_reference_plane, take flags)   │
│     └── stg_catcher_leaderboards (unified 5-source join on catcher_id/season) │
│                                                                               │
│  3. main_intermediate.* (3 views — models/intermediate/)                      │
│     ├── int_zone_geometry_normalized (norm_x, norm_z, signed_edge_distance)   │
│     ├── int_re288_leverage (288-state run swing & breakeven overturn prob)    │
│     └── int_staff_volatility (starter vs. reliever splits & dirt-ball rates)  │
│                                                                               │
│  4. main_marts.* (3 materialized tables — models/marts/)                      │
│     ├── mart_pitch_takes (filtered called takes for ML & ABS simulation)      │
│     ├── mart_catcher_season_value (integrated 2021–2026 season metrics)       │
│     └── mart_stance_fatigue_splits (monthly workload & decay panels)          │
└───────────────────────────────────────────────────────────────────────────────┘
        │
        ▼  [scripts/02–05] — Read-only DuckDB queries, float32 arrays, Matplotlib
outputs/
 ├── figures/  (framing_border_decay.png, abs_ev_heatmap.png,
 │              staff_volatility_blocking.png, stance_fatigue_curves.png,
 │              catcher_variance_compression.png)
 ├── tables/   (framing_abs_catcher_summary.csv, bullpen_steals_catcher_summary.csv,
 │              stance_fatigue_monthly_summary.csv, era_percentile_spreads.csv)
 └── scouting_brief.md
```

## Low-RAM Engineering Design

This pipeline is engineered to run reliably on resource-constrained Linux machines (4 GB system RAM, dual-core CPUs) without cloud warehouses or Docker:

* **Streaming Per-File DuckDB Ingestion (06_ingest_savant.py)**: Downloads half-month Statcast windows (1–15 and 16–end of month) sequentially into .part temporary files with HTML error-page detection, then loads them into DuckDB via CREATE TABLE + INSERT INTO ... BY NAME one CSV at a time under SET memory_limit = '1GB'; SET threads = 1; SET preserve_insertion_order = false;.
* **SQL-First Filtering & Compact Dtypes (02–05)**: Queries DuckDB in read_only=True mode (memory_limit = '1536MB'), filters non-shadow pitches in SQL before materializing pandas DataFrames, casts numeric features to float32 / int8, runs chunked NumPy predictions (to_numpy(dtype=np.float32)), and invokes gc.collect() between stages.
* **Non-Interactive Plotting**: Uses matplotlib.use("Agg") across all visualization scripts to avoid GUI display server memory overhead.

## Data Quality & Testing (36 dbt Tests)

All staging, intermediate, and mart models are validated via dbt build with 36 automated schema and integrity tests:

* **Source Completeness (models/staging/schema.yml)**: Enforces not_null constraints on natural keys (game_pk, at_bat_number, pitch_number, pitcher, batter, id, player_id, start_year, entity_id, entity_name).
* **Surrogate Key Uniqueness & Domain Integrity**: Validates unique and not_null on pitch_uid (stg_statcast_pitches, mart_pitch_takes), catcher_season_uid (stg_catcher_leaderboards, mart_catcher_season_value), and catcher_month_uid (mart_stance_fatigue_splits), alongside accepted_values checks on zone_reference_plane (['front_of_plate', 'middle_of_plate_abs']).
* **Runtime Python Assertions**: Every modeling script verifies table/column existence via information_schema.columns, asserts (season, catcher_id) key uniqueness before joins, enforces finite numeric bounds, and isolates pre-2025 training splits (season <= 2024) from out-of-time validation (season == 2025) and 2026 ABS evaluation (season == 2026).

## Reproduction Steps

### Environment Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Ingest Raw Data into DuckDB

```bash
python scripts/01_ingest_savant.py
```

### Build & Test dbt Models

(Close any open .duckdb viewer tabs in VS Code before running dbt build to prevent file-lock conflicts.)

```bash
cp profiles.yml.example profiles.yml
dbt debug
dbt build
```

### Run Modeling, Visualization & Reporting Scripts

```bash
python scripts/01_ingest_savant.py
python scripts/02_framing_abs_model.py
python scripts/03_bullpen_steals.py
python scripts/04_stance_durability.py
python scripts/05_variance_report.py
```

### (Optional) Run Sequential Prefect Workflow

```bash
# Full end-to-end run (ingest -> dbt build -> models)
python flow.py

# Reuse existing DuckDB raw tables (dbt build -> models)
python flow.py --skip-ingest
```
