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
from sklearn.linear_model import Ridge


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "catcher_eval.duckdb"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

DUCKDB_MEMORY_LIMIT = "1536MB"
MIN_MONTHLY_SHADOW_TAKES = 40
MIN_STANCE_PITCHES = 500


def connect_readonly() -> duckdb.DuckDBPyConnection:
    """Open DuckDB in read-only mode with strict memory caps."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found at {DB_PATH}")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}';")
    con.execute("SET threads = 1;")
    con.execute("SET preserve_insertion_order = false;")
    return con


def verify_mart_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Verify mart_stance_fatigue_splits exists and contains required columns."""
    req_cols = {
        "catcher_month_uid", "catcher_id", "catcher_name", "season", "game_month",
        "monthly_pitches", "monthly_games", "cumulative_season_pitches",
        "monthly_shadow_takes", "monthly_shadow_strike_rate",
        "monthly_blocked_balls", "monthly_dirt_block_rate", "monthly_staff_dirt_rate",
        "knee_down_pct", "both_up_pct", "one_knee_framing_runs", "one_knee_blocking_runs",
        "pop_time_2b", "exchange_time",
    }
    rows = con.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'main_marts'
          AND table_name = 'mart_stance_fatigue_splits'
        """
    ).fetchall()
    if not rows:
        raise RuntimeError("Missing required mart table: main_marts.mart_stance_fatigue_splits")
    missing = req_cols - {r[0] for r in rows}
    if missing:
        raise RuntimeError(f"Missing columns in main_marts.mart_stance_fatigue_splits: {sorted(missing)}")


def load_stance_fatigue() -> pd.DataFrame:
    """Load monthly workload and stance splits from mart_stance_fatigue_splits."""
    con = connect_readonly()
    query = """
        SELECT
            catcher_month_uid,
            CAST(catcher_id AS INTEGER) AS catcher_id,
            COALESCE(NULLIF(TRIM(catcher_name), ''), 'Unknown (' || CAST(catcher_id AS VARCHAR) || ')') AS catcher_name,
            CAST(season AS SMALLINT) AS season,
            CAST(game_month AS TINYINT) AS game_month,
            CAST(monthly_pitches AS INTEGER) AS monthly_pitches,
            CAST(monthly_games AS INTEGER) AS monthly_games,
            CAST(cumulative_season_pitches AS INTEGER) AS cumulative_season_pitches,
            CAST(monthly_shadow_takes AS INTEGER) AS monthly_shadow_takes,
            CAST(monthly_shadow_strike_rate AS FLOAT) AS monthly_shadow_strike_rate,
            CAST(monthly_blocked_balls AS INTEGER) AS monthly_blocked_balls,
            CAST(monthly_dirt_block_rate AS FLOAT) AS monthly_dirt_block_rate,
            CAST(monthly_staff_dirt_rate AS FLOAT) AS monthly_staff_dirt_rate,
            CAST(knee_down_pct AS FLOAT) AS knee_down_pct,
            CAST(both_up_pct AS FLOAT) AS both_up_pct,
            CAST(one_knee_framing_runs AS FLOAT) AS one_knee_framing_runs,
            CAST(one_knee_blocking_runs AS FLOAT) AS one_knee_blocking_runs,
            CAST(pop_time_2b AS FLOAT) AS pop_time_2b,
            CAST(exchange_time AS FLOAT) AS exchange_time
        FROM main_marts.mart_stance_fatigue_splits
        WHERE catcher_id IS NOT NULL
          AND season IS NOT NULL
          AND game_month BETWEEN 3 AND 10
        ORDER BY season, catcher_id, game_month
    """
    try:
        verify_mart_schema(con)
        df = con.execute(query).df()
    finally:
        con.close()

    if df.empty:
        raise RuntimeError("0 rows returned from main_marts.mart_stance_fatigue_splits.")
    if df.duplicated(subset=["catcher_id", "season", "game_month"]).any():
        raise RuntimeError("Duplicate (catcher_id, season, game_month) rows detected.")

    # Normalize knee_down_pct to [0, 1] if stored on [0, 100] scale
    valid_kd = pd.to_numeric(df["knee_down_pct"], errors="coerce")
    if valid_kd.dropna().max() > 1.0:
        df["knee_down_share"] = (valid_kd / 100.0).astype("float32")
    else:
        df["knee_down_share"] = valid_kd.astype("float32")

    df["stance_archetype"] = np.select(
        [
            df["knee_down_share"].isna(),
            df["knee_down_share"] >= 0.75,
            df["knee_down_share"] <= 0.25,
        ],
        [
            "Unclassified",
            "Primary Knee-Down (>=75%)",
            "Traditional / Both-Up (<=25%)",
        ],
        default="Hybrid Stance (25-75%)",
    )

    print(f"[LOAD] {len(df):,} catcher-month rows loaded from mart_stance_fatigue_splits")
    return df


def analyze_stance_tradeoffs_and_fatigue(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate stance trade-offs and within-season cumulative workload decay."""
    # 1. Within-catcher-season demeaned shadow strike rate (isolates within-year fatigue from catcher talent)
    qual_month = (
        df["monthly_shadow_takes"].notna()
        & (df["monthly_shadow_takes"] >= MIN_MONTHLY_SHADOW_TAKES)
        & np.isfinite(pd.to_numeric(df["monthly_shadow_strike_rate"], errors="coerce"))
        & df["cumulative_season_pitches"].notna()
    )

    sub = df.loc[qual_month].copy()
    if len(sub) < 20:
        raise RuntimeError(f"Insufficient qualified catcher-months ({len(sub)}) for fatigue modeling.")

    # Compute catcher-season weighted mean shadow strike rate and deviation by month
    season_means = (
        sub.groupby(["catcher_id", "season"], as_index=False)
        .apply(
            lambda g: pd.Series(
                {
                    "season_avg_shadow_cs": np.average(
                        g["monthly_shadow_strike_rate"], weights=g["monthly_shadow_takes"]
                    ),
                    "season_months_n": len(g),
                }
            ),
            include_groups=False,
        )
    )
    sub = sub.merge(season_means, on=["catcher_id", "season"], how="left")
    sub["within_season_cs_delta"] = sub["monthly_shadow_strike_rate"] - sub["season_avg_shadow_cs"]

    # Fit within-season cumulative pitch workload slope (per 10,000 pitches) across stance archetypes
    fit_sub = sub[(sub["season_months_n"] >= 3) & (sub["stance_archetype"] != "Unclassified")].copy()
    print("\n--- Within-Season Shadow Strike Rate Decay by Stance Archetype (Min 3 Months, >=40 Shadow Takes/Mo) ---")
    for archetype, grp in fit_sub.groupby("stance_archetype"):
        if len(grp) < 10:
            continue
        X = (grp["cumulative_season_pitches"].to_numpy(dtype=np.float32) / 10_000.0).reshape(-1, 1)
        y = grp["within_season_cs_delta"].to_numpy(dtype=np.float32)
        w = grp["monthly_shadow_takes"].to_numpy(dtype=np.float32)
        reg = Ridge(alpha=1.0).fit(X, y, sample_weight=w)
        slope_pct_per_10k = float(reg.coef_[0]) * 100.0
        print(
            f"  {archetype:30s} | n_months={len(grp):4d} | "
            f"Slope per 10k pitches: {slope_pct_per_10k:+.3f} pct pts"
        )

    # 2. Season-level stance framing vs. blocking trade-off summary
    con = connect_readonly()
    try:
        season_stance = con.execute(
            """
            SELECT
                season,
                catcher_id,
                catcher_name,
                stance_pitches,
                knee_down_pct,
                one_knee_framing_runs,
                one_knee_blocking_runs,
                pop_time_2b,
                exchange_time
            FROM main_marts.mart_catcher_season_value
            WHERE stance_pitches >= ?
              AND knee_down_pct IS NOT NULL
            ORDER BY season, catcher_id
            """,
            [MIN_STANCE_PITCHES],
        ).df()
    finally:
        con.close()

    if not season_stance.empty:
        kd_norm = season_stance["knee_down_pct"] / (100.0 if season_stance["knee_down_pct"].max() > 1.0 else 1.0)
        season_stance["stance_bucket"] = np.where(
            kd_norm >= 0.75,
            "Primary Knee-Down (>=75%)",
            np.where(kd_norm <= 0.25, "Traditional (<=25%)", "Hybrid (25-75%)"),
        )
        tradeoff_summary = (
            season_stance.groupby("stance_bucket", as_index=False)
            .agg(
                catcher_seasons=("catcher_id", "count"),
                mean_knee_down_pct=("knee_down_pct", "mean"),
                mean_1k_framing_runs=("one_knee_framing_runs", "mean"),
                mean_1k_blocking_runs=("one_knee_blocking_runs", "mean"),
                mean_pop_time_2b=("pop_time_2b", "mean"),
                mean_exchange_time=("exchange_time", "mean"),
            )
        )
        print(f"\n--- Stance Biomechanical Trade-Offs (Min {MIN_STANCE_PITCHES} Stance Pitches) ---")
        print(tradeoff_summary.to_string(index=False))

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = TABLES_DIR / "stance_fatigue_monthly_summary.csv"
    sub.sort_values(["season", "catcher_id", "game_month"], inplace=True)
    sub.to_csv(out_csv, index=False)
    print(f"\n[OUT] Saved monthly stance & fatigue table -> {out_csv}")
    return sub


def plot_stance_fatigue_curves(sub: pd.DataFrame) -> None:
    """Plot cumulative pitch workload fatigue curves and stance framing/blocking trade-offs."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = sub[sub["stance_archetype"] != "Unclassified"].copy()
    if plot_df.empty:
        print("[WARN] No classified stance rows available for plotting.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    sns.set_style("whitegrid")

    # Panel 1: Binned cumulative workload vs. within-season shadow strike rate delta
    bins = [0, 2500, 5000, 7500, 10000, 13000, 20000]
    labels = ["0-2.5k", "2.5k-5k", "5k-7.5k", "7.5k-10k", "10k-13k", "13k+"]
    plot_df["workload_bin"] = pd.cut(plot_df["cumulative_season_pitches"], bins=bins, labels=labels, include_lowest=True)

    curve = (
        plot_df.groupby(["stance_archetype", "workload_bin"], observed=False)
        .agg(
            mean_delta=("within_season_cs_delta", "mean"),
            n=("within_season_cs_delta", "count"),
        )
        .reset_index()
    )
    curve = curve[curve["n"] >= 5]

    for archetype, grp in curve.groupby("stance_archetype"):
        axes[0].plot(
            grp["workload_bin"].astype(str),
            grp["mean_delta"] * 100.0,
            marker="o",
            linewidth=2.2,
            label=archetype,
        )

    axes[0].axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    axes[0].set_title("Within-Season Framing Decay by Cumulative Workload", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Cumulative Season Pitches Caught", fontsize=9.5)
    axes[0].set_ylabel("Shadow Strike Rate vs. Season Avg (pct pts)", fontsize=9.5)
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel 2: Season-level one-knee framing runs vs. one-knee blocking runs
    season_pts = (
        plot_df.drop_duplicates(subset=["catcher_id", "season"])
        .dropna(subset=["one_knee_framing_runs", "one_knee_blocking_runs", "knee_down_share"])
    )
    if not season_pts.empty:
        sc = axes[1].scatter(
            season_pts["one_knee_framing_runs"],
            season_pts["one_knee_blocking_runs"],
            c=season_pts["knee_down_share"] * 100.0,
            cmap="coolwarm",
            alpha=0.75,
            s=36,
        )
        cbar = plt.colorbar(sc, ax=axes[1])
        cbar.set_label("Knee-Down Stance Usage (%)", fontsize=9)
        axes[1].axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        axes[1].axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
        axes[1].set_title("One-Knee Stance Trade-Off: Framing vs. Blocking Runs", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("One-Knee Framing Runs Above Avg", fontsize=9.5)
        axes[1].set_ylabel("One-Knee Blocking Runs Above Avg", fontsize=9.5)
    else:
        axes[1].text(0.5, 0.5, "No season-level one-knee run splits available.", ha="center", va="center")
        axes[1].set_axis_off()

    plt.tight_layout()
    out_path = FIGURES_DIR / "stance_fatigue_curves.png"
    plt.savefig(out_path, dpi=160)
    plt.close()
    gc.collect()
    print(f"[PLOT] Saved stance durability & fatigue chart -> {out_path}")


def main() -> None:
    started = perf_counter()
    print("=== Running 04_stance_durability.py ===")

    df = load_stance_fatigue()
    sub = analyze_stance_tradeoffs_and_fatigue(df)
    plot_stance_fatigue_curves(sub)

    del df, sub
    gc.collect()
    print(f"=== Completed 04_stance_durability.py in {perf_counter() - started:.1f}s ===")


if __name__ == "__main__":
    main()
