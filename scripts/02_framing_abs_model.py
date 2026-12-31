import gc
from pathlib import Path
from time import perf_counter

import duckdb
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend minimizes RAM overhead
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


# Paths & resource limits
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "catcher_eval.duckdb"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

DUCKDB_MEMORY_LIMIT = "1536MB"
MAX_TOTAL_ROWS = 450_000           # Caps total rows loaded into pandas/scikit-learn RAM
CHALLENGE_LOSS_OPTION_COST = 0.25  # Assumed option cost (runs) of losing an ABS challenge
MIN_SHADOW_TAKES = 250             # Minimum estimated season shadow takes for leaderboard display
PRIOR_SHADOW_TAKES = 500.0         # Reliability shrinkage prior strength (toward 0 runs/1k)


def connect_readonly() -> duckdb.DuckDBPyConnection:
    """Open DuckDB in read-only mode with strict memory caps."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"DuckDB database not found at {DB_PATH}")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}';")
    con.execute("SET threads = 1;")
    con.execute("SET preserve_insertion_order = false;")
    return con


def verify_marts_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Verify required mart tables, columns, and key uniqueness before querying."""
    expected = {
        ("main_marts", "mart_pitch_takes"): {
            "pitch_uid", "season", "catcher_id", "catcher_name", "zone_reference_plane",
            "pitcher_hand", "batter_stand", "pitcher_role", "balls", "strikes",
            "norm_x", "norm_z", "signed_edge_distance_in", "release_speed",
            "call_flip_run_swing", "abs_breakeven_overturn_prob",
            "is_geometric_strike", "is_called_strike",
        },
        ("main_marts", "mart_catcher_season_value"): {
            "season", "catcher_id", "framing_runs", "abs_challenges",
            "abs_overturns", "abs_overturn_pct", "abs_challenge_runs_above_avg",
        },
    }

    for (schema, table), req_cols in expected.items():
        rows = con.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = ? AND table_name = ?
            """,
            [schema, table],
        ).fetchall()
        if not rows:
            raise RuntimeError(f"Missing required mart table: {schema}.{table}")
        found_cols = {r[0] for r in rows}
        missing = req_cols - found_cols
        if missing:
            raise RuntimeError(f"Missing columns in {schema}.{table}: {sorted(missing)}")


def load_shadow_takes() -> tuple[pd.DataFrame, float]:
    """Load a memory-capped sample of shadow-zone called takes ([-2.5, +2.5] in) with strict null checks."""
    started = perf_counter()
    con = connect_readonly()

    base_where = """
        WHERE is_shadow_zone = TRUE
          AND is_called_strike IN (0, 1)
          AND is_geometric_strike IS NOT NULL
          AND catcher_id IS NOT NULL
          AND season IS NOT NULL
          AND norm_x IS NOT NULL
          AND norm_z IS NOT NULL
          AND signed_edge_distance_in BETWEEN -2.5 AND 2.5
          AND balls BETWEEN 0 AND 3
          AND strikes BETWEEN 0 AND 2
          AND call_flip_run_swing IS NOT NULL
          AND call_flip_run_swing >= 0.0
          AND abs_breakeven_overturn_prob IS NOT NULL
    """

    try:
        verify_marts_schema(con)

        total_eligible = con.execute(
            f"SELECT COUNT(*) FROM main_marts.mart_pitch_takes {base_where}"
        ).fetchone()[0]

        if total_eligible == 0:
            raise RuntimeError("0 eligible shadow-zone called takes found in main_marts.mart_pitch_takes.")

        if total_eligible > MAX_TOTAL_ROWS:
            query = f"""
                WITH ordered_takes AS (
                    SELECT
                        pitch_uid,
                        CAST(season AS SMALLINT) AS season,
                        CAST(catcher_id AS INTEGER) AS catcher_id,
                        COALESCE(NULLIF(TRIM(catcher_name), ''), 'Unknown (' || CAST(catcher_id AS VARCHAR) || ')') AS catcher_name,
                        zone_reference_plane,
                        pitcher_hand,
                        batter_stand,
                        pitcher_role,
                        CAST(balls AS TINYINT) AS balls,
                        CAST(strikes AS TINYINT) AS strikes,
                        CAST(norm_x AS FLOAT) AS norm_x,
                        CAST(norm_z AS FLOAT) AS norm_z,
                        CAST(signed_edge_distance_in AS FLOAT) AS signed_edge_distance_in,
                        CAST(release_speed AS FLOAT) AS release_speed,
                        CAST(call_flip_run_swing AS FLOAT) AS call_flip_run_swing,
                        CAST(abs_breakeven_overturn_prob AS FLOAT) AS abs_breakeven_overturn_prob,
                        CAST(is_geometric_strike AS TINYINT) AS is_geometric_strike,
                        CAST(is_called_strike AS TINYINT) AS is_called_strike
                    FROM main_marts.mart_pitch_takes
                    {base_where}
                    ORDER BY pitch_uid
                )
                SELECT * EXCLUDE (pitch_uid)
                FROM ordered_takes
                USING SAMPLE reservoir({MAX_TOTAL_ROWS} ROWS) REPEATABLE (42)
                ORDER BY pitch_uid
            """
        else:
            query = f"""
                SELECT
                    CAST(season AS SMALLINT) AS season,
                    CAST(catcher_id AS INTEGER) AS catcher_id,
                    COALESCE(NULLIF(TRIM(catcher_name), ''), 'Unknown (' || CAST(catcher_id AS VARCHAR) || ')') AS catcher_name,
                    zone_reference_plane,
                    pitcher_hand,
                    batter_stand,
                    pitcher_role,
                    CAST(balls AS TINYINT) AS balls,
                    CAST(strikes AS TINYINT) AS strikes,
                    CAST(norm_x AS FLOAT) AS norm_x,
                    CAST(norm_z AS FLOAT) AS norm_z,
                    CAST(signed_edge_distance_in AS FLOAT) AS signed_edge_distance_in,
                    CAST(release_speed AS FLOAT) AS release_speed,
                    CAST(call_flip_run_swing AS FLOAT) AS call_flip_run_swing,
                    CAST(abs_breakeven_overturn_prob AS FLOAT) AS abs_breakeven_overturn_prob,
                    CAST(is_geometric_strike AS TINYINT) AS is_geometric_strike,
                    CAST(is_called_strike AS TINYINT) AS is_called_strike
                FROM main_marts.mart_pitch_takes
                {base_where}
                ORDER BY pitch_uid
            """

        df = con.execute(query).df()
    finally:
        con.close()

    sample_scale = float(total_eligible) / float(len(df))

    # Validate binary targets and categorical domain strings explicitly
    if not set(df["is_called_strike"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected values in is_called_strike: {df['is_called_strike'].unique()}")
    if not set(df["is_geometric_strike"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected values in is_geometric_strike: {df['is_geometric_strike'].unique()}")

    valid_planes = {"front_of_plate", "middle_of_plate_abs"}
    found_planes = set(df["zone_reference_plane"].dropna().unique())
    if not found_planes.issubset(valid_planes):
        raise ValueError(f"Unexpected zone_reference_plane values: {found_planes - valid_planes}")

    # Compact binary & derived features
    df["is_abs_era"] = (df["zone_reference_plane"] == "middle_of_plate_abs").astype("int8")
    df["same_hand_battery"] = (
        df["pitcher_hand"].notna()
        & df["batter_stand"].notna()
        & (df["pitcher_hand"] == df["batter_stand"])
    ).astype("int8")
    df["is_reliever"] = (df["pitcher_role"] == "reliever").astype("int8")
    df["radial_zone_dist"] = np.sqrt(df["norm_x"] ** 2 + df["norm_z"] ** 2).astype("float32")
    df["count_leverage"] = (df["balls"] - df["strikes"]).astype("int8")

    # Missed geometric strike: rulebook strike (signed_edge_distance_in <= 0.0) called a ball
    df["missed_geometric_strike"] = (
        (df["signed_edge_distance_in"] <= 0.0) & (df["is_called_strike"] == 0)
    ).astype("int8")

    df.drop(columns=["zone_reference_plane", "pitcher_hand", "batter_stand", "pitcher_role"], inplace=True)
    gc.collect()

    elapsed = perf_counter() - started
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(
        f"[LOAD] {len(df):,} of {total_eligible:,} shadow takes loaded "
        f"(scale={sample_scale:.2f}x) in {elapsed:.1f}s ({mem_mb:.1f} MB RAM)"
    )
    return df, sample_scale


def fit_called_strike_model(df: pd.DataFrame) -> pd.DataFrame:
    """Fit a zero-leakage pre-2025 baseline called-strike model and score all loaded takes."""
    started = perf_counter()

    feature_cols = [
        "norm_x",
        "norm_z",
        "signed_edge_distance_in",
        "radial_zone_dist",
        "balls",
        "strikes",
        "count_leverage",
        "release_speed",
        "same_hand_battery",
        "is_reliever",
        "is_abs_era",
    ]

    # Strict temporal split: train exclusively on pre-2025 seasons so 2025 validation never leaks
    train_mask = df["season"] <= 2024
    if not train_mask.any():
        raise RuntimeError(
            "No pre-2025 training seasons (season <= 2024) found; aborting to prevent temporal leakage."
        )

    x_train = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float32)
    y_train = df.loc[train_mask, "is_called_strike"].to_numpy(dtype=np.int8)

    if len(np.unique(y_train)) < 2:
        raise RuntimeError("Pre-2025 training set contains fewer than 2 target classes; cannot fit classifier.")

    model = HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=31,
        learning_rate=0.06,
        min_samples_leaf=200,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(x_train, y_train)
    del x_train, y_train
    gc.collect()

    val_mask = df["season"] == 2025
    if val_mask.any():
        x_val = df.loc[val_mask, feature_cols].to_numpy(dtype=np.float32)
        y_val = df.loc[val_mask, "is_called_strike"].to_numpy(dtype=np.int8)
        val_probs = model.predict_proba(x_val)[:, 1]
        brier = brier_score_loss(y_val, val_probs)

        if len(np.unique(y_val)) == 2:
            ll = log_loss(y_val, val_probs, labels=[0, 1])
            auc = roc_auc_score(y_val, val_probs)
            print(
                f"[MODEL] 2025 Holdout Validation ({len(y_val):,} pitches) -> "
                f"LogLoss: {ll:.4f} | Brier: {brier:.4f} | AUC: {auc:.4f}"
            )
        else:
            print(
                f"[MODEL] 2025 Holdout Validation ({len(y_val):,} pitches, single class) -> "
                f"Brier: {brier:.4f} | LogLoss/AUC skipped"
            )
        del x_val, y_val, val_probs
        gc.collect()
    else:
        print("[WARN] No 2025 holdout rows available for out-of-time validation.")

    # Chunked prediction using NumPy slices to keep peak allocation minimal
    probs = np.empty(len(df), dtype=np.float32)
    chunk_size = 150_000
    for start in range(0, len(df), chunk_size):
        end = min(start + chunk_size, len(df))
        x_chunk = df.iloc[start:end][feature_cols].to_numpy(dtype=np.float32)
        probs[start:end] = model.predict_proba(x_chunk)[:, 1]

    df["expected_cs_prob"] = probs
    df["cs_above_expected"] = (df["is_called_strike"].astype("float32") - df["expected_cs_prob"]).astype("float32")
    # Note: pooled residual attribution captures catcher framing plus unmodeled umpire/park effects
    df["residual_framing_runs"] = (df["cs_above_expected"] * df["call_flip_run_swing"]).astype("float32")

    del probs
    gc.collect()

    elapsed = perf_counter() - started
    print(f"[MODEL] Baseline strike probabilities computed in {elapsed:.1f}s")
    return df


def summarize_catcher_seasons(df: pd.DataFrame, sample_scale: float) -> pd.DataFrame:
    """Aggregate reliability-adjusted framing rates and join official Savant season totals."""
    grouped = (
        df.groupby(["season", "catcher_id", "catcher_name", "is_abs_era"], as_index=False)
        .agg(
            sampled_shadow_takes=("is_called_strike", "count"),
            actual_cs_rate=("is_called_strike", "mean"),
            expected_cs_rate=("expected_cs_prob", "mean"),
            sampled_cs_above_exp=("cs_above_expected", "sum"),
            sampled_residual_framing_runs=("residual_framing_runs", "sum"),
            sampled_missed_strikes=("missed_geometric_strike", "sum"),
        )
    )

    # Scale sampled counts back to full-season shadow-take exposure
    grouped["est_shadow_takes"] = (grouped["sampled_shadow_takes"] * sample_scale).round().astype("int32")
    grouped["est_missed_strikes"] = (grouped["sampled_missed_strikes"] * sample_scale).round().astype("int32")

    # Zero-centered reliability shrinkage rate: raw_rate * (n / (n + PRIOR_SHADOW_TAKES))
    grouped["reliability_weight"] = grouped["est_shadow_takes"] / (
        grouped["est_shadow_takes"] + PRIOR_SHADOW_TAKES
    )
    grouped["raw_runs_per_1k"] = (
        grouped["sampled_residual_framing_runs"] / grouped["sampled_shadow_takes"]
    ) * 1000.0
    grouped["shrunk_framing_runs_per_1k"] = grouped["raw_runs_per_1k"] * grouped["reliability_weight"]
    grouped["is_qualified"] = grouped["est_shadow_takes"] >= MIN_SHADOW_TAKES

    con = connect_readonly()
    try:
        savant_df = con.execute(
            """
            SELECT
                season,
                catcher_id,
                framing_runs AS savant_framing_runs,
                abs_challenges,
                abs_overturns,
                abs_overturn_pct,
                abs_challenge_runs_above_avg
            FROM main_marts.mart_catcher_season_value
            """
        ).df()
    finally:
        con.close()

    if savant_df.duplicated(subset=["season", "catcher_id"]).any():
        raise RuntimeError("Duplicate (season, catcher_id) keys detected in main_marts.mart_catcher_season_value.")

    summary = grouped.merge(savant_df, on=["season", "catcher_id"], how="left")
    summary.sort_values(["season", "shrunk_framing_runs_per_1k"], ascending=[False, False], inplace=True)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = TABLES_DIR / "framing_abs_catcher_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"[OUT] Saved catcher framing & ABS summary -> {out_csv}")

    qualified = summary[summary["is_qualified"]]
    for era_flag, label in [(0, "Pre-ABS Era (2021-2025)"), (1, "ABS Challenge Era (2026)")]:
        sub = qualified[qualified["is_abs_era"] == era_flag]
        if not sub.empty:
            top5 = sub.nlargest(5, "shrunk_framing_runs_per_1k")[
                [
                    "season",
                    "catcher_name",
                    "est_shadow_takes",
                    "shrunk_framing_runs_per_1k",
                    "savant_framing_runs",
                    "abs_challenge_runs_above_avg",
                ]
            ]
            print(f"\n--- Top 5 Qualified Catchers by Shrunk Framing Rate (Runs / 1k Shadow Takes): {label} ---")
            print(top5.to_string(index=False))

    return summary


def plot_border_decay(df: pd.DataFrame) -> None:
    """Plot year-by-year (2021-2026) called-strike probability decay across [-2.5, +2.5] in border distance."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    bins = np.linspace(-2.5, 2.5, 26)
    dist_bin = pd.cut(df["signed_edge_distance_in"], bins=bins, include_lowest=True)

    plot_df = pd.DataFrame(
        {
            "season": df["season"].astype(int),
            "dist_bin": dist_bin,
            "signed_edge_distance_in": df["signed_edge_distance_in"],
            "is_called_strike": df["is_called_strike"],
            "expected_cs_prob": df["expected_cs_prob"],
        }
    )

    curve = (
        plot_df.groupby(["season", "dist_bin"], observed=False)
        .agg(
            mean_dist=("signed_edge_distance_in", "mean"),
            actual_cs=("is_called_strike", "mean"),
            expected_cs=("expected_cs_prob", "mean"),
            n=("is_called_strike", "count"),
        )
        .reset_index()
        .dropna(subset=["mean_dist"])
    )
    curve = curve[curve["n"] >= 25]

    plt.figure(figsize=(10.5, 5.8))
    sns.set_style("whitegrid")

    seasons_sorted = sorted(curve["season"].unique())
    pre_abs_seasons = [yr for yr in seasons_sorted if yr < 2026]
    pre_palette = sns.color_palette("Blues", n_colors=max(len(pre_abs_seasons) + 2, 3))[2:]
    pre_color_map = dict(zip(pre_abs_seasons, pre_palette))

    for yr in seasons_sorted:
        grp = curve[curve["season"] == yr]
        if yr >= 2026:
            plt.plot(
                grp["mean_dist"],
                grp["actual_cs"] * 100.0,
                marker="o",
                markersize=5,
                linewidth=2.6,
                color="#d62728",
                label=f"{yr} (Middle-of-Plate ABS Era) — Actual",
                zorder=5,
            )
            plt.plot(
                grp["mean_dist"],
                grp["expected_cs"] * 100.0,
                linestyle=":",
                linewidth=1.8,
                color="#d62728",
                label=f"{yr} — Model Expected",
                zorder=4,
            )
        else:
            color = pre_color_map.get(yr, "#4c72b0")
            plt.plot(
                grp["mean_dist"],
                grp["actual_cs"] * 100.0,
                marker=".",
                markersize=4,
                linewidth=1.6,
                alpha=0.85,
                color=color,
                label=f"{yr} (Pre-ABS) — Actual",
            )

    plt.axvline(0.0, color="#222222", linestyle="--", linewidth=1.3, label="Rulebook Zone Border (0.0 in)")
    plt.title(
        "Annual Called-Strike Probability Decay Across Strike-Zone Border (2021–2026)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Signed Distance from Nearest Zone Edge (inches; negative = inside zone)", fontsize=10)
    plt.ylabel("Called-Strike Probability (%)", fontsize=10)
    plt.legend(frameon=True, fontsize=8.5, ncol=2)
    plt.tight_layout()

    out_path = FIGURES_DIR / "framing_border_decay.png"
    plt.savefig(out_path, dpi=160)
    plt.close()

    del plot_df, curve
    gc.collect()
    print(f"[PLOT] Saved year-by-year border decay chart -> {out_path}")


def plot_abs_ev_heatmap(df: pd.DataFrame) -> None:
    """Simulate 2026 ABS defensive challenge EV strictly on 2026 called balls within [-2.0, +2.0] in."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Filter strictly to 2026 ABS era, defensive challenge-eligible called balls, within [-2.0, +2.0] in
    eligible_mask = (
        (df["season"] == 2026)
        & (df["is_abs_era"] == 1)
        & (df["is_called_strike"] == 0)
        & (df["signed_edge_distance_in"] >= -2.0)
        & (df["signed_edge_distance_in"] <= 2.0)
    )
    sub = df.loc[
        eligible_mask,
        ["balls", "strikes", "signed_edge_distance_in", "call_flip_run_swing", "abs_breakeven_overturn_prob"],
    ].copy()

    if sub.empty:
        print("[WARN] No 2026 called balls found in [-2.0, +2.0] in window; skipping ABS EV heatmap.")
        return

    # Signed convention in int_zone_geometry_normalized: negative = inside zone, positive = outside zone
    dist_inside = -sub["signed_edge_distance_in"]
    sub["sim_overturn_prob"] = 1.0 / (1.0 + np.exp(-2.1 * dist_inside))

    # Net EV of challenging a called ball (call_flip_run_swing = ball-to-strike run swing; 0.25 = assumed loss cost)
    sub["challenge_ev_runs"] = (
        sub["sim_overturn_prob"] * sub["call_flip_run_swing"]
        - (1.0 - sub["sim_overturn_prob"]) * CHALLENGE_LOSS_OPTION_COST
    )

    sub["count_str"] = sub["balls"].astype(str) + "-" + sub["strikes"].astype(str)
    edge_bins = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    edge_labels = [
        "-2.0 to -1.5\n(Deep Strike)",
        "-1.5 to -1.0",
        "-1.0 to -0.5",
        "-0.5 to 0.0\n(Border Strike)",
        "0.0 to +0.5\n(Just Off)",
        "+0.5 to +1.0",
        "+1.0 to +1.5",
        "+1.5 to +2.0\n(Clear Ball)",
    ]
    sub["edge_band"] = pd.cut(sub["signed_edge_distance_in"], bins=edge_bins, labels=edge_labels, include_lowest=True)

    count_order = ["0-0", "1-0", "0-1", "2-0", "1-1", "0-2", "3-0", "2-1", "1-2", "3-1", "2-2", "3-2"]
    pivot = (
        sub.pivot_table(
            index="count_str",
            columns="edge_band",
            values="challenge_ev_runs",
            aggfunc="mean",
            observed=False,
        )
        .reindex(count_order)
    )

    ref_breakeven = sub["abs_breakeven_overturn_prob"].dropna()
    ref_label = (
        f"RE288 Reference Breakeven Mean: {ref_breakeven.mean():.1%}"
        if not ref_breakeven.empty
        else "RE288 Reference Breakeven: N/A"
    )

    plt.figure(figsize=(11, 6.4))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        center=0.0,
        cbar_kws={"label": f"Simulated Net Run Gain (Assumes {CHALLENGE_LOSS_OPTION_COST:.2f} Run Loss Cost)"},
    )
    plt.title(
        f"2026 ABS Defensive Challenge EV on Called Balls ({ref_label})",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.xlabel("Signed Distance from Nearest Strike-Zone Edge (inches; negative = inside zone)", fontsize=10)
    plt.ylabel("Ball-Strike Count", fontsize=10)
    plt.tight_layout()

    out_path = FIGURES_DIR / "abs_ev_heatmap.png"
    plt.savefig(out_path, dpi=160)
    plt.close()

    del sub, pivot
    gc.collect()
    print(f"[PLOT] Saved 2026 ABS EV heatmap -> {out_path}")


def main() -> None:
    started = perf_counter()
    print("=== Running 02_framing_abs_model.py ===")

    df, sample_scale = load_shadow_takes()
    df = fit_called_strike_model(df)
    summarize_catcher_seasons(df, sample_scale)
    plot_border_decay(df)
    plot_abs_ev_heatmap(df)

    del df
    gc.collect()

    elapsed = perf_counter() - started
    print(f"=== Completed 02_framing_abs_model.py in {elapsed:.1f}s ===")


if __name__ == "__main__":
    main()
