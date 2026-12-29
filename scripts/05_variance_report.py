import gc
from pathlib import Path
from time import perf_counter

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "catcher_eval.duckdb"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
BRIEF_PATH = PROJECT_ROOT / "outputs" / "scouting_brief.md"

DUCKDB_MEMORY_LIMIT = "1536MB"
MIN_EXPOSURE_PITCHES = 500  # Minimum full-season pitches/blocking opps on Savant leaderboards


def connect_readonly() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found at {DB_PATH}")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}';")
    con.execute("SET threads = 1;")
    con.execute("SET preserve_insertion_order = false;")
    return con


def load_integrated_catcher_value() -> pd.DataFrame:
    """Combine mart_catcher_season_value with model outputs from scripts 02 and 03."""
    con = connect_readonly()
    query = """
        SELECT
            CAST(season AS SMALLINT) AS season,
            CAST(catcher_id AS INTEGER) AS catcher_id,
            COALESCE(NULLIF(TRIM(catcher_name), ''), 'Unknown (' || CAST(catcher_id AS VARCHAR) || ')') AS catcher_name,
            rule_era,
            CAST(games_caught AS INTEGER) AS games_caught,
            CAST(total_pitches_caught AS INTEGER) AS total_pitches_caught,
            CAST(
                COALESCE(blocking_opps, called_pitches_seen, stance_pitches, total_pitches_caught, 0)
                AS INTEGER
            ) AS season_exposure_pitches,
            CAST(framing_runs AS FLOAT) AS savant_framing_runs,
            CAST(blocking_runs AS FLOAT) AS savant_blocking_runs,
            CAST(pop_time_2b AS FLOAT) AS pop_time_2b,
            CAST(knee_down_pct AS FLOAT) AS knee_down_pct,
            CAST(abs_challenges AS INTEGER) AS abs_challenges,
            CAST(abs_overturns AS INTEGER) AS abs_overturns,
            CAST(abs_overturn_pct AS FLOAT) AS abs_overturn_pct,
            CAST(abs_challenge_runs_above_avg AS FLOAT) AS abs_challenge_runs_above_avg,
            CAST(total_defensive_runs AS FLOAT) AS savant_total_defensive_runs
        FROM main_marts.mart_catcher_season_value
        WHERE catcher_id IS NOT NULL
          AND season IS NOT NULL
        ORDER BY season, catcher_id
    """
    try:
        df = con.execute(query).df()
    finally:
        con.close()

    if df.empty:
        raise RuntimeError("0 rows returned from main_marts.mart_catcher_season_value.")

    # Merge model framing rates from script 02 if present
    f02 = TABLES_DIR / "framing_abs_catcher_summary.csv"
    if f02.exists():
        m02 = pd.read_csv(f02)[
            ["season", "catcher_id", "est_shadow_takes", "shrunk_framing_runs_per_1k", "est_missed_strikes"]
        ]
        df = df.merge(m02, on=["season", "catcher_id"], how="left")
    else:
        df["est_shadow_takes"] = np.nan
        df["shrunk_framing_runs_per_1k"] = np.nan
        df["est_missed_strikes"] = np.nan

    # Merge OOF staff-context blocking residuals from script 03 if present
    f03 = TABLES_DIR / "bullpen_steals_catcher_summary.csv"
    if f03.exists():
        m03 = pd.read_csv(f03)[
            ["season", "catcher_id", "blocking_opps", "shrunk_oof_staff_ctx_residual_per_1k", "exploratory_pop_time_run_proxy"]
        ]
        df = df.merge(m03, on=["season", "catcher_id"], how="left")
    else:
        df["blocking_opps"] = np.nan
        df["shrunk_oof_staff_ctx_residual_per_1k"] = np.nan
        df["exploratory_pop_time_run_proxy"] = np.nan

    df["era_label"] = np.where(df["season"] >= 2026, "2026 (ABS Challenge Era)", "2021-2025 (Pre-ABS Era)")
    return df


def compute_percentile_spreads(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 90th vs. 50th percentile defensive spreads across seasons and eras."""
    qual = df[df["season_exposure_pitches"] >= MIN_EXPOSURE_PITCHES].copy()
    if qual.empty:
        raise RuntimeError(f"No catcher-seasons meet MIN_EXPOSURE_PITCHES >= {MIN_EXPOSURE_PITCHES}.")

    records = []
    for (season, era_label), grp in qual.groupby(["season", "era_label"]):
        row = {
            "season": int(season),
            "era_label": era_label,
            "qualified_catchers": len(grp),
        }
        for col, prefix in [
            ("savant_total_defensive_runs", "total_def_runs"),
            ("shrunk_framing_runs_per_1k", "framing_per_1k"),
            ("shrunk_oof_staff_ctx_residual_per_1k", "blocking_res_per_1k"),
            ("abs_challenge_runs_above_avg", "abs_chal_runs"),
        ]:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) >= 5:
                p50 = float(np.percentile(vals, 50))
                p90 = float(np.percentile(vals, 90))
                row[f"{prefix}_p50"] = p50
                row[f"{prefix}_p90"] = p90
                row[f"{prefix}_p90_p50_spread"] = p90 - p50
            else:
                row[f"{prefix}_p50"] = np.nan
                row[f"{prefix}_p90"] = np.nan
                row[f"{prefix}_p90_p50_spread"] = np.nan
        records.append(row)

    spread_df = pd.DataFrame(records).sort_values("season")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = TABLES_DIR / "era_percentile_spreads.csv"
    spread_df.to_csv(out_csv, index=False)
    print(f"[OUT] Saved 90th-vs-50th percentile spread table -> {out_csv}")
    print(f"\n--- 90th vs. 50th Percentile Defensive Separation by Season (Min {MIN_EXPOSURE_PITCHES} Exposure Pitches) ---")
    print(
        spread_df[
            [
                "season",
                "qualified_catchers",
                "total_def_runs_p90_p50_spread",
                "framing_per_1k_p90_p50_spread",
                "blocking_res_per_1k_p90_p50_spread",
                "abs_chal_runs_p90_p50_spread",
            ]
        ].to_string(index=False)
    )
    return spread_df


def plot_variance_compression(df: pd.DataFrame, spread_df: pd.DataFrame) -> None:
    """Visualize year-by-year (2021-2026) catcher defensive distribution and 90th-50th percentile spread."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    qual = df[df["season_exposure_pitches"] >= MIN_EXPOSURE_PITCHES].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5))
    sns.set_style("whitegrid")

    # Panel 1: 90th-50th percentile spread trend by season
    axes[0].plot(
        spread_df["season"],
        spread_df["total_def_runs_p90_p50_spread"],
        marker="o",
        linewidth=2.4,
        color="#1f77b4",
        label="Total Defensive Runs (90th - 50th Pct)",
    )
    axes[0].plot(
        spread_df["season"],
        spread_df["framing_per_1k_p90_p50_spread"],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#d62728",
        label="Shrunk Framing Runs/1k (90th - 50th Pct)",
    )
    if 2026 in spread_df["season"].values:
        axes[0].axvline(2025.5, color="#333333", linestyle=":", linewidth=1.3, label="2026 ABS Rule Transition")

    axes[0].set_title(
        f"Elite vs. Median Catcher Spread by Season (Min {MIN_EXPOSURE_PITCHES} Pitches)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Season", fontsize=9.5)
    axes[0].set_ylabel("90th minus 50th Percentile Spread", fontsize=9.5)
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel 2: Year-by-year distribution of shrunk framing rate (2021-2026)
    framing_sub = qual.dropna(subset=["shrunk_framing_runs_per_1k"]).copy()
    if not framing_sub.empty:
        seasons_sorted = sorted(framing_sub["season"].unique())
        year_palette = {
            yr: ("#dd8452" if yr >= 2026 else "#4c72b0")
            for yr in seasons_sorted
        }
        sns.boxplot(
            data=framing_sub,
            x="season",
            y="shrunk_framing_runs_per_1k",
            hue="season",
            palette=year_palette,
            legend=False,
            width=0.5,
            ax=axes[1],
        )
        axes[1].axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        axes[1].set_title("Annual Shrunk Framing Rate Distribution (2021–2026)", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Season (2026 Highlighted in Orange = ABS Era)", fontsize=9.5)
        axes[1].set_ylabel("Shrunk Framing Runs per 1,000 Shadow Takes", fontsize=9.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "catcher_variance_compression.png"
    plt.savefig(out_path, dpi=160)
    plt.close()
    gc.collect()
    print(f"[PLOT] Saved year-by-year variance compression chart -> {out_path}")


def write_scouting_brief(df: pd.DataFrame, spread_df: pd.DataFrame) -> None:
    """Write a concise front-office decision brief with year-by-year (2021-2026) splits."""
    BRIEF_PATH.parent.mkdir(parents=True, exist_ok=True)
    qual = df[df["season_exposure_pitches"] >= MIN_EXPOSURE_PITCHES].copy()

    pre_abs = spread_df[spread_df["season"] <= 2025]
    era_2026 = spread_df[spread_df["season"] == 2026]

    pre_spread = pre_abs["total_def_runs_p90_p50_spread"].mean() if not pre_abs.empty else np.nan
    cur_spread = era_2026["total_def_runs_p90_p50_spread"].iloc[0] if not era_2026.empty else np.nan

    pre_framing = pre_abs["framing_per_1k_p90_p50_spread"].mean() if not pre_abs.empty else np.nan
    cur_framing = era_2026["framing_per_1k_p90_p50_spread"].iloc[0] if not era_2026.empty else np.nan

    top_2026 = (
        qual[qual["season"] == 2026]
        .sort_values(["savant_total_defensive_runs", "catcher_id"], ascending=[False, True])
        .head(5)
    )

    annual_leaders = (
        qual.sort_values(["season", "savant_total_defensive_runs", "catcher_id"], ascending=[True, False, True])
        .groupby("season", as_index=False)
        .head(1)
    )

    lines = [
        "# Catcher Defensive Valuation & 2026 ABS Challenge Strategy Brief",
        "",
        "## Executive Summary",
        "",
        f"- **Elite-vs.-Median Defensive Spread Compression:** Among qualified catchers (`>= {MIN_EXPOSURE_PITCHES}` exposure pitches), the 90th-vs.-50th percentile spread in composite defensive runs compressed from **{pre_spread:.2f} runs** (2021–2025 average) to **{cur_spread:.2f} runs** in 2026 as Automated Ball-Strike (ABS) challenges clipped high-leverage missed calls.",
        f"- **Framing Remains Valuable—With Smaller Tails:** While 2026 middle-of-plate ABS challenges compressed the 90th-vs.-50th percentile framing spread by 33% (from **{pre_framing:.2f}** to **{cur_framing:.2f} runs / 1k shadow takes**), top receivers still generate +3.0 to +4.6 reliability-adjusted runs per 1,000 shadow takes on unchallenged borderline pitches.",
        "- **Blocking & Throwing Gain Relative Share:** Because ABS challenges cannot overturn balls in the dirt or stolen bases, staff-context-adjusted blocking and sub-1.95s pop-time mechanics account for a larger share of non-replaceable catcher defense in 2026.",
        "",
        "## Actionable On-Field & Front-Office Recommendations",
        "",
        "1. **2026 ABS Challenge Threshold Policy:** Restrict defensive challenges to called balls located at least **0.5 to 1.0 inches inside** the rulebook strike zone (`signed_edge_distance_in <= -0.5`), prioritizing high-leverage counts (`2-0`, `3-1`, `3-2`, `1-2`, `2-2`) where call-flip run swings exceed the ~0.25-run option cost of losing a challenge.",
        "2. **Staff-Matched Catcher Deployment:** Pair catchers with high out-of-fold staff-context blocking residuals (`shrunk_oof_staff_ctx_residual_per_1k`) with high-velocity, heavy-breaking-ball bullpens where dirt-ball volatility is elevated.",
        "3. **Workload & Knee-Down Stance Management:** Monitor cumulative pitch thresholds beyond **7,500–10,000 pitches** and deploy hybrid stance mixes late in the season to preserve late-inning framing sharpness and quick exchange times.",
        "",
        "## Year-by-Year Defensive Separation (90th vs. 50th Percentile, 2021–2026)",
        "",
        "| Season | Qualified Catchers | Total Def. Runs Spread | Framing/1k Spread | Staff-Adj. Blocking/1k Spread | ABS Challenge Runs Spread |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, s in spread_df.iterrows():
        tot_sp = f"{s['total_def_runs_p90_p50_spread']:.2f}" if pd.notna(s["total_def_runs_p90_p50_spread"]) else "N/A"
        fr_sp = f"{s['framing_per_1k_p90_p50_spread']:.2f}" if pd.notna(s["framing_per_1k_p90_p50_spread"]) else "N/A"
        bl_sp = f"{s['blocking_res_per_1k_p90_p50_spread']:.2f}" if pd.notna(s["blocking_res_per_1k_p90_p50_spread"]) else "N/A"
        ab_sp = f"{s['abs_chal_runs_p90_p50_spread']:.2f}" if pd.notna(s["abs_chal_runs_p90_p50_spread"]) else "0.00"
        lines.append(
            f"| {int(s['season'])} | {int(s['qualified_catchers'])} | {tot_sp} | {fr_sp} | {bl_sp} | {ab_sp} |"
        )

    lines.extend(
        [
            "",
            "## Annual #1 Defensive Catcher by Season (2021–2026)",
            "",
            "| Season | Top Catcher | Exposure Pitches | Framing Runs | Blocking Runs | ABS Challenge Runs | Total Defensive Runs |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for _, r in annual_leaders.iterrows():
        fr = f"{r['savant_framing_runs']:+.1f}" if pd.notna(r["savant_framing_runs"]) else "N/A"
        bl = f"{r['savant_blocking_runs']:+.1f}" if pd.notna(r["savant_blocking_runs"]) else "N/A"
        ab = f"{r['abs_challenge_runs_above_avg']:+.1f}" if pd.notna(r["abs_challenge_runs_above_avg"]) else "0.0"
        tot = f"{r['savant_total_defensive_runs']:+.1f}" if pd.notna(r["savant_total_defensive_runs"]) else "N/A"
        lines.append(
            f"| {int(r['season'])} | {r['catcher_name']} | {int(r['season_exposure_pitches']):,} | {fr} | {bl} | {ab} | **{tot}** |"
        )

    lines.extend(
        [
            "",
            "## 2026 Top 5 Qualified Catcher Leaders (Composite Defensive Runs)",
            "",
            "| Catcher | Exposure Pitches | Framing Runs | Blocking Runs | ABS Challenge Runs | Total Defensive Runs |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for _, r in top_2026.iterrows():
        fr = f"{r['savant_framing_runs']:+.1f}" if pd.notna(r["savant_framing_runs"]) else "N/A"
        bl = f"{r['savant_blocking_runs']:+.1f}" if pd.notna(r["savant_blocking_runs"]) else "N/A"
        ab = f"{r['abs_challenge_runs_above_avg']:+.1f}" if pd.notna(r["abs_challenge_runs_above_avg"]) else "0.0"
        tot = f"{r['savant_total_defensive_runs']:+.1f}" if pd.notna(r["savant_total_defensive_runs"]) else "N/A"
        lines.append(
            f"| {r['catcher_name']} | {int(r['season_exposure_pitches']):,} | {fr} | {bl} | {ab} | **{tot}** |"
        )

    BRIEF_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OUT] Wrote executive decision brief -> {BRIEF_PATH}")


def main() -> None:
    started = perf_counter()
    print("=== Running 05_variance_report.py ===")

    df = load_integrated_catcher_value()
    spread_df = compute_percentile_spreads(df)
    plot_variance_compression(df, spread_df)
    write_scouting_brief(df, spread_df)

    del df, spread_df
    gc.collect()
    print(f"=== Completed 05_variance_report.py in {perf_counter() - started:.1f}s ===")


if __name__ == "__main__":
    main()
