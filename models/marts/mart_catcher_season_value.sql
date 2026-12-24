WITH pitch_agg AS (
    SELECT
        z.catcher_id,
        z.season,
        COUNT(*) AS total_pitches_caught,
        COUNT(DISTINCT z.game_pk) AS games_caught,
        SUM(CASE WHEN z.is_called_take THEN 1 ELSE 0 END) AS called_takes_caught,
        SUM(CASE WHEN z.is_shadow_zone AND z.is_called_take THEN 1 ELSE 0 END) AS shadow_takes_caught,
        AVG(CASE WHEN z.is_shadow_zone AND z.is_called_take THEN z.is_called_strike END) AS empirical_shadow_strike_rate,
        SUM(z.is_blocked_ball) AS statcast_blocked_balls,
        AVG(CASE WHEN s.pitcher_role = 'reliever' THEN 1.0 ELSE 0.0 END) AS reliever_pitch_share,
        AVG(s.pitcher_dirt_ball_rate) AS avg_staff_dirt_ball_rate,
        AVG(s.pitcher_avg_velo) AS avg_staff_velo
    FROM {{ ref('int_zone_geometry_normalized') }} z
    LEFT JOIN {{ ref('int_staff_volatility') }} s
        ON z.pitch_uid = s.pitch_uid
    GROUP BY z.catcher_id, z.season
)

SELECT
    l.catcher_season_uid,
    l.catcher_id,
    l.season,
    l.catcher_name,
    CASE WHEN l.season >= 2026 THEN 'abs_challenge_era' ELSE 'pre_abs_era' END AS rule_era,

    -- Workload & Staff Context
    COALESCE(p.total_pitches_caught, 0) AS total_pitches_caught,
    COALESCE(p.games_caught, 0) AS games_caught,
    COALESCE(p.called_takes_caught, 0) AS called_takes_caught,
    COALESCE(p.shadow_takes_caught, 0) AS shadow_takes_caught,
    p.empirical_shadow_strike_rate,
    COALESCE(p.statcast_blocked_balls, 0) AS statcast_blocked_balls,
    p.reliever_pitch_share,
    p.avg_staff_dirt_ball_rate,
    p.avg_staff_velo,

    -- Framing
    l.called_pitches_seen,
    l.framing_runs,
    l.shadow_strike_rate,

    -- Blocking
    l.blocking_opps,
    l.blocks_above_avg,
    l.blocking_runs,
    l.actual_pb_wp,
    l.expected_pb_wp,

    -- Pop Time & Throwing
    l.pop_time_2b,
    l.pop_time_2b_cs,
    l.pop_time_2b_sb,
    l.exchange_time,
    l.arm_strength_mph,
    l.sba_2b,

    -- Stance
    l.stance_pitches,
    l.knee_down_pct,
    l.both_up_pct,
    l.one_knee_framing_runs,
    l.one_knee_blocking_runs,

    -- 2026 ABS Challenge Value
    l.abs_challenges,
    l.abs_overturns,
    l.abs_confirms,
    l.abs_overturn_pct,
    l.abs_runs_gained_vs_exp,
    l.abs_challenge_runs_above_avg,

    -- Composite Defensive Run Value (Framing + Blocking + ABS Challenge Runs)
    COALESCE(l.framing_runs, 0.0)
        + COALESCE(l.blocking_runs, 0.0)
        + COALESCE(l.abs_challenge_runs_above_avg, 0.0) AS total_defensive_runs

FROM {{ ref('stg_catcher_leaderboards') }} l
LEFT JOIN pitch_agg p
    ON l.catcher_id = p.catcher_id
   AND l.season = p.season
