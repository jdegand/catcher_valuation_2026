WITH monthly_pitches AS (
    SELECT
        z.catcher_id,
        z.season,
        z.game_month,
        COUNT(*) AS monthly_pitches,
        COUNT(DISTINCT z.game_pk) AS monthly_games,
        SUM(CASE WHEN z.is_shadow_zone AND z.is_called_take THEN 1 ELSE 0 END) AS monthly_shadow_takes,
        AVG(CASE WHEN z.is_shadow_zone AND z.is_called_take THEN z.is_called_strike END) AS monthly_shadow_strike_rate,
        SUM(z.is_blocked_ball) AS monthly_blocked_balls,
        AVG(CASE WHEN z.is_blocked_ball = 1 THEN 1.0 ELSE 0.0 END) AS monthly_dirt_block_rate,
        AVG(s.pitcher_dirt_ball_rate) AS monthly_staff_dirt_rate
    FROM {{ ref('int_zone_geometry_normalized') }} z
    LEFT JOIN {{ ref('int_staff_volatility') }} s
        ON z.pitch_uid = s.pitch_uid
    WHERE z.game_month BETWEEN 3 AND 10
    GROUP BY z.catcher_id, z.season, z.game_month
)

SELECT
    m.catcher_id || '-' || m.season || '-' || m.game_month AS catcher_month_uid,
    m.catcher_id,
    l.catcher_name,
    m.season,
    m.game_month,
    m.monthly_pitches,
    m.monthly_games,
    SUM(m.monthly_pitches) OVER (
        PARTITION BY m.catcher_id, m.season
        ORDER BY m.game_month
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_season_pitches,
    m.monthly_shadow_takes,
    m.monthly_shadow_strike_rate,
    m.monthly_blocked_balls,
    m.monthly_dirt_block_rate,
    m.monthly_staff_dirt_rate,
    l.knee_down_pct,
    l.both_up_pct,
    l.one_knee_framing_runs,
    l.one_knee_blocking_runs,
    l.pop_time_2b,
    l.exchange_time
FROM monthly_pitches m
INNER JOIN {{ ref('stg_catcher_leaderboards') }} l
    ON m.catcher_id = l.catcher_id
   AND m.season = l.season
