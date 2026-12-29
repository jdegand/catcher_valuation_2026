import gc
from pathlib import Path
from time import perf_counter

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "catcher_eval.duckdb"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

DUCKDB_MEMORY_LIMIT = "1536MB"
MIN_BLOCKING_OPPS = 300       # Minimum blocking opportunities to enter staff-context fit
PRIOR_BLOCKING_OPPS = 600.0   # Heuristic reliability shrinkage prior strength (toward 0 runs/1k)
MIN_SBA_2B = 10               # Minimum Savant-tracked 2B pop-time attempts for throwing benchmarks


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
    """Verify mart_catcher_season_value exists and contains all required columns."""
    req_cols = {
        "season", "catcher_id", "catcher_name", "rule_era",
        "total_pitches_caught", "games_caught", "statcast_blocked_balls",
        "reliever_pitch_share", "avg_staff_dirt_ball_rate", "avg_staff_velo",
        "blocking_opps", "blocks_above_avg", "blocking_runs",
        "actual_pb_wp", "expected_pb_wp",
        "pop_time_2b", "pop_time_2b_cs", "pop_time_2b_sb",
        "exchange_time", "arm_strength_mph", "sba_2b",
    }
    rows = con.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'main_marts'
          AND table_name = 'mart_catcher_season_value'
        """
    ).fetchall()
    if not rows:
        raise RuntimeError("Missing required mart table: main_marts.mart_catcher_season_value")
    found_cols = {r[0] for r in rows}
    missing = req_cols - found_cols
    if missing:
        raise RuntimeError(f"Missing columns in main_marts.mart_catcher_season_value: {sorted(missing)}")


def load_season_value() -> pd.DataFrame:
    """Load catcher-season defensive metrics and validate keys, scales, and domains."""
    con = connect_readonly()
    query = """
        SELECT
            CAST(season AS SMALLINT) AS season,
            CAST(catcher_id AS INTEGER) AS catcher_id,
            COALESCE(NULLIF(TRIM(catcher_name), ''), 'Unknown (' || CAST(catcher_id AS VARCHAR) || ')') AS catcher_name,
            rule_era,
            CAST(total_pitches_caught AS INTEGER) AS total_pitches_caught,
            CAST(games_caught AS INTEGER) AS games_caught,
            CAST(statcast_blocked_balls AS INTEGER) AS statcast_blocked_balls,
            CAST(reliever_pitch_share AS FLOAT) AS reliever_pitch_share,
            CAST(avg_staff_dirt_ball_rate AS FLOAT) AS avg_staff_dirt_ball_rate,
            CAST(avg_staff_velo AS FLOAT) AS avg_staff_velo,
            CAST(blocking_opps AS INTEGER) AS blocking_opps,
            CAST(blocks_above_avg AS FLOAT) AS blocks_above_avg,
            CAST(blocking_runs AS FLOAT) AS blocking_runs,
            CAST(actual_pb_wp AS INTEGER) AS actual_pb_wp,
            CAST(expected_pb_wp AS FLOAT) AS expected_pb_wp,
            CAST(pop_time_2b AS FLOAT) AS pop_time_2b,
            CAST(pop_time_2b_cs AS FLOAT) AS pop_time_2b_cs,
            CAST(pop_time_2b_sb AS FLOAT) AS pop_time_2b_sb,
            CAST(exchange_time AS FLOAT) AS exchange_time,
            CAST(arm_strength_mph AS FLOAT) AS arm_strength_mph,
            CAST(sba_2b AS INTEGER) AS sba_2b
        FROM main_marts.mart_catcher_season_value
        WHERE catcher_id IS NOT NULL
          AND season IS NOT NULL
        ORDER BY season, catcher_id
    """
    try:
        verify_mart_schema(con)
        df = con.execute(query).df()
    finally:
        con.close()

    if df.empty:
        raise RuntimeError("0 rows returned from main_marts.mart_catcher_season_value.")
    if df.duplicated(subset=["season", "catcher_id"]).any():
        raise RuntimeError("Duplicate (season, catcher_id) rows detected in mart_catcher_season_value.")
    if not np.isfinite(df["catcher_id"].to_numpy()).all():
        raise ValueError("Non-finite catcher_id values found in mart_catcher_season_value.")

    # Verify proportion scales are [0, 1] rather than [0, 100]
    for prop_col in ["reliever_pitch_share", "avg_staff_dirt_ball_rate"]:
        valid_prop = pd.to_numeric(df[prop_col], errors="coerce").dropna()
        if not valid_prop.empty and ((valid_prop < 0.0).any() or (valid_prop > 1.0).any()):
            raise ValueError(f"Column {prop_col} has values outside [0, 1] proportion scale.")

    # Verify plausible MLB pitch velocity bounds (mph, allowing position-player lob innings)
    valid_velo = pd.to_numeric(df["avg_staff_velo"], errors="coerce").dropna()
    if not valid_velo.empty and ((valid_velo < 40.0).any() or (valid_velo > 105.0).any()):
        raise ValueError("Column avg_staff_velo contains implausible values outside [40, 105] mph.")

    print(f"[LOAD] {len(df):,} catcher-season rows loaded from mart_catcher_season_value")
    return df


def model_staff_context_blocking(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive OOF staff-context blocking residuals with heuristic reliability shrinkage."""
    valid_rate = (
        df["blocking_runs"].notna()
        & df["blocking_opps"].notna()
        & (df["blocking_opps"] > 0)
    )
    df["raw_blocking_runs_per_1k"] = np.where(
        valid_rate,
        (df["blocking_runs"] / df["blocking_opps"]) * 1000.0,
        np.nan,
    )

    # Savant n_pbwp and x_pbwp are observed vs. expected passed-ball/wild-pitch counts
    valid_pb = (
        df["actual_pb_wp"].notna()
        & df["expected_pb_wp"].notna()
        & (df["actual_pb_wp"] >= 0)
        & (df["expected_pb_wp"] >= 0)
        & valid_rate
    )
    df["pb_wp_diff_count"] = np.where(valid_pb, df["expected_pb_wp"] - df["actual_pb_wp"], np.nan)
    df["pb_wp_diff_per_1k"] = np.where(valid_pb, (df["pb_wp_diff_count"] / df["blocking_opps"]) * 1000.0, np.nan)

    staff_cols = ["avg_staff_dirt_ball_rate", "avg_staff_velo", "reliever_pitch_share"]
    for col in staff_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    staff_mat = df[staff_cols].to_numpy(dtype=np.float32)
    rate_vec = pd.to_numeric(df["raw_blocking_runs_per_1k"], errors="coerce").to_numpy(dtype=np.float32)

    valid_mask = (
        df["blocking_opps"].notna()
        & (df["blocking_opps"] >= MIN_BLOCKING_OPPS)
        & np.isfinite(rate_vec)
        & np.isfinite(staff_mat).all(axis=1)
    )
    df["is_blocking_qualified"] = valid_mask

    sub = df.loc[valid_mask].copy()
    if len(sub) < 15:
        raise RuntimeError(f"Insufficient qualified rows ({len(sub)}) with >= {MIN_BLOCKING_OPPS} opps.")

    # Include season fixed effects alongside continuous staff context features
    season_dummies = pd.get_dummies(sub["season"], prefix="yr", drop_first=True, dtype=np.float32)
    X_raw = np.hstack([sub[staff_cols].to_numpy(dtype=np.float32), season_dummies.to_numpy(dtype=np.float32)])
    y = sub["raw_blocking_runs_per_1k"].to_numpy(dtype=np.float32)
    weights = sub["blocking_opps"].to_numpy(dtype=np.float32)
    groups = sub["catcher_id"].to_numpy(dtype=np.int32)
    seasons_vec = sub["season"].to_numpy(dtype=np.int16)

    # Out-of-fold GroupKFold by catcher_id (descriptive OOF staff-context adjustment, not causal skill)
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        raise RuntimeError("Fewer than 2 unique catchers in qualified sample; cannot run GroupKFold.")

    gkf = GroupKFold(n_splits=n_splits)
    oof_expected_weighted = np.empty(len(sub), dtype=np.float32)
    oof_expected_unweighted = np.empty(len(sub), dtype=np.float32)

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_raw, y, groups), start=1):
        missing_seasons = set(seasons_vec[val_idx]) - set(seasons_vec[train_idx])
        if missing_seasons:
            print(f"[WARN] Fold {fold_idx}: validation seasons {sorted(missing_seasons)} absent from training fold.")

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[train_idx])
        X_va = scaler.transform(X_raw[val_idx])

        # Opportunity-weighted fit targets exposure-weighted league expectation
        ridge_w = Ridge(alpha=5.0)
        ridge_w.fit(X_tr, y[train_idx], sample_weight=weights[train_idx])
        oof_expected_weighted[val_idx] = ridge_w.predict(X_va)

        # Unweighted fit for OOF rank-sensitivity comparison
        ridge_u = Ridge(alpha=5.0)
        ridge_u.fit(X_tr, y[train_idx])
        oof_expected_unweighted[val_idx] = ridge_u.predict(X_va)

    oof_res_weighted = y - oof_expected_weighted
    oof_res_unweighted = y - oof_expected_unweighted
    rank_corr = spearmanr(oof_res_weighted, oof_res_unweighted).statistic

    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(X_raw)
    ridge_full = Ridge(alpha=5.0).fit(X_full, y, sample_weight=weights)
    coef_str = ", ".join(
        f"{name}={coef:+.3f}" for name, coef in zip(staff_cols, ridge_full.coef_[: len(staff_cols)])
    )
    print(
        f"[MODEL] OOF Staff-Context Ridge ({n_splits}-fold GroupKFold, min_opps={MIN_BLOCKING_OPPS}): "
        f"{coef_str} | OOF Weighted vs. Unweighted Rank Spearman r={rank_corr:.3f}"
    )

    # Heuristic reliability weight toward 0.0 (prior strength = PRIOR_BLOCKING_OPPS)
    sub["oof_staff_expected_per_1k"] = oof_expected_weighted
    sub["oof_staff_ctx_residual_per_1k"] = oof_res_weighted
    sub["heuristic_reliability_weight"] = sub["blocking_opps"] / (sub["blocking_opps"] + PRIOR_BLOCKING_OPPS)
    sub["shrunk_oof_staff_ctx_residual_per_1k"] = (
        sub["oof_staff_ctx_residual_per_1k"] * sub["heuristic_reliability_weight"]
    )

    merge_cols = [
        "season",
        "catcher_id",
        "oof_staff_expected_per_1k",
        "oof_staff_ctx_residual_per_1k",
        "heuristic_reliability_weight",
        "shrunk_oof_staff_ctx_residual_per_1k",
    ]
    df = df.merge(sub[merge_cols], on=["season", "catcher_id"], how="left")
    return df


def evaluate_throwing_and_steals(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize 2B pop-time mechanics and an exploratory throwing sensitivity proxy."""
    # Note: sba_2b is Savant's count of tracked 2B steal attempts with valid pop-time measurements
    qual_throw = (
        df["sba_2b"].notna()
        & (df["sba_2b"] >= MIN_SBA_2B)
        & np.isfinite(pd.to_numeric(df["pop_time_2b"], errors="coerce"))
    )
    df["is_throwing_qualified"] = qual_throw
    df["pop_time_diff_vs_2s"] = np.where(qual_throw, 2.00 - df["pop_time_2b"], np.nan)

    # Exploratory sensitivity proxy: assumes +0.009 CS probability per 0.01s faster pop time * 0.18 runs/CS
    df["exploratory_pop_time_run_proxy"] = np.where(
        qual_throw,
        df["sba_2b"] * (df["pop_time_diff_vs_2s"] * 0.90) * 0.18,
        np.nan,
    )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = TABLES_DIR / "bullpen_steals_catcher_summary.csv"
    df.sort_values(
        ["season", "shrunk_oof_staff_ctx_residual_per_1k", "catcher_id"],
        ascending=[False, False, True],
        na_position="last",
        inplace=True,
    )
    df.to_csv(out_csv, index=False)
    print(f"[OUT] Saved staff-context blocking & throwing table -> {out_csv}")

    qualified = df[df["is_blocking_qualified"]].copy()
    top_by_season = (
        qualified.sort_values(["season", "shrunk_oof_staff_ctx_residual_per_1k"], ascending=[False, False])
        .groupby("season", as_index=False)
        .head(2)
    )
    print(
        f"\n--- Top 2 Catchers per Season by Shrunk OOF Staff-Context Blocking Residual "
        f"(Min {MIN_BLOCKING_OPPS} Opps, Heuristic Prior={int(PRIOR_BLOCKING_OPPS)}) ---"
    )
    print(
        top_by_season[
            [
                "season",
                "catcher_name",
                "blocking_opps",
                "raw_blocking_runs_per_1k",
                "oof_staff_ctx_residual_per_1k",
                "heuristic_reliability_weight",
                "shrunk_oof_staff_ctx_residual_per_1k",
                "pop_time_2b",
            ]
        ].to_string(index=False)
    )
    return df


def plot_staff_volatility_blocking(df: pd.DataFrame) -> None:
    """Plot raw blocking rates, OOF staff-context residuals, and qualified 2B pop-time mechanics separately."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sub = df[df["is_blocking_qualified"]].copy()
    if sub.empty:
        print("[WARN] No qualified blocking rows to plot.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    sns.set_style("whitegrid")

    seasons_sorted = sorted(sub["season"].unique())
    palette = sns.color_palette("viridis", n_colors=len(seasons_sorted))
    season_colors = dict(zip(seasons_sorted, palette))

    # Panel 1: Raw blocking rate vs. staff dirt-ball rate (colored by season)
    for yr in seasons_sorted:
        yr_df = sub[sub["season"] == yr]
        axes[0].scatter(
            yr_df["avg_staff_dirt_ball_rate"],
            yr_df["raw_blocking_runs_per_1k"],
            color=season_colors[yr],
            alpha=0.65,
            s=30,
            label=str(yr),
        )
    axes[0].axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    axes[0].set_title(f"Raw Blocking Runs/1k vs. Dirt-Ball Rate\n(Min {MIN_BLOCKING_OPPS} Opps)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Staff Dirt-Ball Rate (Blocked Balls / Pitches)", fontsize=9.5)
    axes[0].set_ylabel("Raw Blocking Runs per 1,000 Opps", fontsize=9.5)
    axes[0].legend(title="Season", frameon=True, fontsize=8)

    # Panel 2: Shrunk OOF staff-context residual vs. staff dirt-ball rate (separate y-axis quantity)
    for yr in seasons_sorted:
        yr_df = sub[sub["season"] == yr]
        axes[1].scatter(
            yr_df["avg_staff_dirt_ball_rate"],
            yr_df["shrunk_oof_staff_ctx_residual_per_1k"],
            color=season_colors[yr],
            alpha=0.65,
            s=30,
            label=str(yr),
        )
    axes[1].axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    axes[1].set_title("Shrunk OOF Staff-Context Residual/1k\n(Descriptive Residual After Staff + Season Fit)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Staff Dirt-Ball Rate (Blocked Balls / Pitches)", fontsize=9.5)
    axes[1].set_ylabel("Shrunk OOF Residual per 1,000 Opps", fontsize=9.5)

    # Panel 3: Pop time to 2B vs. exchange time (restricted to >= MIN_SBA_2B tracked attempts)
    throw_sub = df[
        df["is_throwing_qualified"]
        & np.isfinite(pd.to_numeric(df["exchange_time"], errors="coerce"))
        & np.isfinite(pd.to_numeric(df["arm_strength_mph"], errors="coerce"))
    ].copy()

    if not throw_sub.empty:
        sc = axes[2].scatter(
            throw_sub["exchange_time"],
            throw_sub["pop_time_2b"],
            c=throw_sub["arm_strength_mph"],
            cmap="plasma",
            alpha=0.75,
            s=34,
        )
        cbar = plt.colorbar(sc, ax=axes[2])
        cbar.set_label("Max-Effort Arm Strength (mph)", fontsize=9)
        axes[2].axhline(2.00, color="#333333", linestyle="--", linewidth=1.0, label="2.00s Benchmark")
        axes[2].set_title(f"2B Pop Time Decomposition\n(Min {MIN_SBA_2B} Tracked 2B Attempts)", fontsize=10.5, fontweight="bold")
        axes[2].set_xlabel("Exchange Time (seconds)", fontsize=9.5)
        axes[2].set_ylabel("Pop Time to 2B (seconds)", fontsize=9.5)
        axes[2].legend(frameon=True, fontsize=8.5)
    else:
        axes[2].text(
            0.5,
            0.5,
            f"No catcher-seasons with >= {MIN_SBA_2B} tracked 2B attempts\nand complete exchange/arm metrics.",
            ha="center",
            va="center",
            fontsize=10,
            color="#555555",
        )
        axes[2].set_axis_off()

    plt.tight_layout()
    out_path = FIGURES_DIR / "staff_volatility_blocking.png"
    plt.savefig(out_path, dpi=160)
    plt.close()
    gc.collect()
    print(f"[PLOT] Saved staff volatility & pop time chart -> {out_path}")


def main() -> None:
    started = perf_counter()
    print("=== Running 03_bullpen_steals.py ===")

    df = load_season_value()
    df = model_staff_context_blocking(df)
    df = evaluate_throwing_and_steals(df)
    plot_staff_volatility_blocking(df)

    del df
    gc.collect()
    print(f"=== Completed 03_bullpen_steals.py in {perf_counter() - started:.1f}s ===")


if __name__ == "__main__":
    main()
