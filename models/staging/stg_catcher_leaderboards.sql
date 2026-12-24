WITH framing AS (
    SELECT
        CAST(id AS INTEGER) AS catcher_id,
        CAST(regexp_extract(filename, '(\d{4})\.csv$', 1) AS INTEGER) AS season,
        TRIM(name) AS player_name,
        CAST(pitches AS INTEGER) AS called_pitches_seen,
        CAST(rv_tot AS DOUBLE) AS framing_runs,
        CAST(pct_tot AS DOUBLE) AS shadow_strike_rate
    FROM {{ source('raw', 'raw_catcher_framing') }}
    WHERE id IS NOT NULL
      AND regexp_extract(filename, '(\d{4})\.csv$', 1) != ''
),

blocking AS (
    SELECT
        CAST(player_id AS INTEGER) AS catcher_id,
        CAST(start_year AS INTEGER) AS season,
        TRIM(player_name) AS player_name,
        CAST(pitches AS INTEGER) AS blocking_opps,
        CAST(blocks_above_average AS DOUBLE) AS blocks_above_avg,
        CAST(catcher_blocking_runs AS DOUBLE) AS blocking_runs,
        CAST(n_pbwp AS INTEGER) AS actual_pb_wp,
        CAST(x_pbwp AS DOUBLE) AS expected_pb_wp
    FROM {{ source('raw', 'raw_catcher_blocking') }}
    WHERE player_id IS NOT NULL
      AND start_year IS NOT NULL
),

poptime AS (
    SELECT
        CAST(entity_id AS INTEGER) AS catcher_id,
        CAST(regexp_extract(filename, '(\d{4})\.csv$', 1) AS INTEGER) AS season,
        TRIM(entity_name) AS player_name,
        CAST(pop_2b_sba AS DOUBLE) AS pop_time_2b,
        CAST(pop_2b_cs AS DOUBLE) AS pop_time_2b_cs,
        CAST(pop_2b_sb AS DOUBLE) AS pop_time_2b_sb,
        CAST(exchange_2b_3b_sba AS DOUBLE) AS exchange_time,
        CAST(maxeff_arm_2b_3b_sba AS DOUBLE) AS arm_strength_mph,
        CAST(pop_2b_sba_count AS INTEGER) AS sba_2b
    FROM {{ source('raw', 'raw_catcher_poptime') }}
    WHERE entity_id IS NOT NULL
      AND regexp_extract(filename, '(\d{4})\.csv$', 1) != ''
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY entity_id, regexp_extract(filename, '(\d{4})\.csv$', 1)
        ORDER BY pop_2b_sba_count DESC NULLS LAST
    ) = 1
),

stance AS (
    SELECT
        CAST(id AS INTEGER) AS catcher_id,
        CAST(year AS INTEGER) AS season,
        TRIM(name) AS player_name,
        CAST(pitches AS INTEGER) AS stance_pitches,
        CAST(knee_down_pct AS DOUBLE) AS knee_down_pct,
        CAST(both_up_pct AS DOUBLE) AS both_up_pct,
        CAST(one_knee_framing_rv AS DOUBLE) AS one_knee_framing_runs,
        CAST(one_knee_blocking_rv AS DOUBLE) AS one_knee_blocking_runs
    FROM {{ source('raw', 'raw_catcher_stance') }}
    WHERE id IS NOT NULL
      AND year IS NOT NULL
),

all_catcher_seasons AS (
    SELECT catcher_id, season, player_name FROM framing
    UNION
    SELECT catcher_id, season, player_name FROM blocking
    UNION
    SELECT catcher_id, season, player_name FROM poptime
    UNION
    SELECT catcher_id, season, player_name FROM stance
),

deduped_keys AS (
    SELECT
        catcher_id,
        season,
        MAX(player_name) AS catcher_name,
        -- Normalize "Last, First" -> "first last" so it matches raw_abs_challenges.entity_name
        LOWER(
            CASE
                WHEN MAX(player_name) LIKE '%,%' THEN
                    TRIM(SPLIT_PART(MAX(player_name), ',', 2)) || ' ' || TRIM(SPLIT_PART(MAX(player_name), ',', 1))
                ELSE TRIM(MAX(player_name))
            END
        ) AS normalized_full_name
    FROM all_catcher_seasons
    GROUP BY catcher_id, season
),

abs_challenges AS (
    SELECT
        CAST(regexp_extract(filename, '(\d{4})\.csv$', 1) AS INTEGER) AS season,
        LOWER(
            CASE
                WHEN entity_name LIKE '%,%' THEN
                    TRIM(SPLIT_PART(entity_name, ',', 2)) || ' ' || TRIM(SPLIT_PART(entity_name, ',', 1))
                ELSE TRIM(entity_name)
            END
        ) AS normalized_full_name,
        CAST(n_challenges AS INTEGER) AS abs_challenges,
        CAST(n_overturns AS INTEGER) AS abs_overturns,
        CAST(n_confirms AS INTEGER) AS abs_confirms,
        CAST(rate_overturns AS DOUBLE) AS abs_overturn_pct,
        CAST(runs_gained_vs_exp AS DOUBLE) AS abs_runs_gained_vs_exp,
        CAST(runs_above_average AS DOUBLE) AS abs_challenge_runs_above_avg
    FROM {{ source('raw', 'raw_abs_challenges') }}
    WHERE entity_name IS NOT NULL
      AND regexp_extract(filename, '(\d{4})\.csv$', 1) != ''
)

SELECT
    k.catcher_id || '-' || k.season AS catcher_season_uid,
    k.catcher_id,
    k.season,
    k.catcher_name,

    -- Framing
    f.called_pitches_seen,
    f.framing_runs,
    f.shadow_strike_rate,

    -- Blocking
    b.blocking_opps,
    b.blocks_above_avg,
    b.blocking_runs,
    b.actual_pb_wp,
    b.expected_pb_wp,

    -- Pop Time & Throwing
    p.pop_time_2b,
    p.pop_time_2b_cs,
    p.pop_time_2b_sb,
    p.exchange_time,
    p.arm_strength_mph,
    p.sba_2b,

    -- Stance
    s.stance_pitches,
    s.knee_down_pct,
    s.both_up_pct,
    s.one_knee_framing_runs,
    s.one_knee_blocking_runs,

    -- 2026 ABS Challenge System
    COALESCE(a.abs_challenges, 0) AS abs_challenges,
    COALESCE(a.abs_overturns, 0) AS abs_overturns,
    COALESCE(a.abs_confirms, 0) AS abs_confirms,
    a.abs_overturn_pct,
    a.abs_runs_gained_vs_exp,
    COALESCE(a.abs_challenge_runs_above_avg, 0.0) AS abs_challenge_runs_above_avg

FROM deduped_keys k
LEFT JOIN framing f
    ON k.catcher_id = f.catcher_id AND k.season = f.season
LEFT JOIN blocking b
    ON k.catcher_id = b.catcher_id AND k.season = b.season
LEFT JOIN poptime p
    ON k.catcher_id = p.catcher_id AND k.season = p.season
LEFT JOIN stance s
    ON k.catcher_id = s.catcher_id AND k.season = s.season
LEFT JOIN abs_challenges a
    ON k.normalized_full_name = a.normalized_full_name AND k.season = a.season
