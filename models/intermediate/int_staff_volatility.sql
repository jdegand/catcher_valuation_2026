WITH pitcher_appearances AS (
    SELECT
        game_pk,
        season,
        pitcher_id,
        MIN(inning) AS entry_inning,
        MIN(at_bat_number) AS first_ab,
        CASE
            WHEN MIN(inning) = 1 AND MIN(at_bat_number) <= 6 THEN 'starter'
            ELSE 'reliever'
        END AS pitcher_role
    FROM {{ ref('stg_statcast_pitches') }}
    GROUP BY game_pk, season, pitcher_id
),

pitcher_season_profile AS (
    SELECT
        p.season,
        p.pitcher_id,
        a.pitcher_role,
        COUNT(*) AS pitches_thrown,
        AVG(p.release_speed) AS avg_velo,
        STDDEV(p.pfx_z) AS vert_break_sd,
        AVG(CASE WHEN p.pitch_type IN ('SL', 'ST', 'CU', 'KC', 'FS', 'SV') THEN 1.0 ELSE 0.0 END) AS breaking_offspeed_rate,
        AVG(CASE WHEN p.is_blocked_ball = 1 THEN 1.0 ELSE 0.0 END) AS dirt_ball_rate
    FROM {{ ref('stg_statcast_pitches') }} p
    INNER JOIN pitcher_appearances a
        ON p.game_pk = a.game_pk
       AND p.season = a.season
       AND p.pitcher_id = a.pitcher_id
    GROUP BY p.season, p.pitcher_id, a.pitcher_role
)

SELECT
    p.pitch_uid,
    p.game_pk,
    p.season,
    p.catcher_id,
    p.pitcher_id,
    a.pitcher_role,
    sp.avg_velo AS pitcher_avg_velo,
    sp.vert_break_sd AS pitcher_vert_break_sd,
    sp.breaking_offspeed_rate AS pitcher_breaking_offspeed_rate,
    sp.dirt_ball_rate AS pitcher_dirt_ball_rate
FROM {{ ref('stg_statcast_pitches') }} p
INNER JOIN pitcher_appearances a
    ON p.game_pk = a.game_pk
   AND p.season = a.season
   AND p.pitcher_id = a.pitcher_id
LEFT JOIN pitcher_season_profile sp
    ON p.season = sp.season
   AND p.pitcher_id = sp.pitcher_id
   AND a.pitcher_role = sp.pitcher_role
