WITH base_pitches AS (
    SELECT
        pitch_uid,
        game_pk,
        season,
        catcher_id,
        balls,
        strikes,
        outs_when_up,
        is_on_1b,
        is_on_2b,
        is_on_3b,
        is_called_take,
        is_called_strike,
        delta_run_exp
    FROM {{ ref('stg_statcast_pitches') }}
    WHERE balls BETWEEN 0 AND 3
      AND strikes BETWEEN 0 AND 2
      AND outs_when_up BETWEEN 0 AND 2
),

re288_table AS (
    SELECT
        balls,
        strikes,
        outs_when_up,
        is_on_1b,
        is_on_2b,
        is_on_3b,
        COUNT(*) AS state_pitches,
        AVG(CASE WHEN is_called_strike = 1 THEN delta_run_exp END) AS avg_called_strike_dre,
        AVG(CASE WHEN is_called_strike = 0 THEN delta_run_exp END) AS avg_called_ball_dre
    FROM base_pitches
    WHERE is_called_take = TRUE
      AND delta_run_exp IS NOT NULL
    GROUP BY 1, 2, 3, 4, 5, 6
)

SELECT
    p.pitch_uid,
    p.game_pk,
    p.season,
    p.catcher_id,
    p.balls,
    p.strikes,
    p.outs_when_up,
    p.is_on_1b,
    p.is_on_2b,
    p.is_on_3b,
    -- Run value swing from flipping a called ball to a called strike (from fielding team perspective)
    COALESCE(ABS(r.avg_called_ball_dre - r.avg_called_strike_dre), 0.12) AS call_flip_run_swing,
    -- Approximate breakeven overturn probability assuming ~0.25 runs option cost of losing a challenge
    LEAST(
        GREATEST(
            0.25 / (0.25 + COALESCE(ABS(r.avg_called_ball_dre - r.avg_called_strike_dre), 0.12)),
            0.35
        ),
        0.90
    ) AS abs_breakeven_overturn_prob
FROM base_pitches p
LEFT JOIN re288_table r
    ON p.balls = r.balls
   AND p.strikes = r.strikes
   AND p.outs_when_up = r.outs_when_up
   AND p.is_on_1b = r.is_on_1b
   AND p.is_on_2b = r.is_on_2b
   AND p.is_on_3b = r.is_on_3b
