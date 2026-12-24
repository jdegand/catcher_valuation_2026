SELECT
    z.pitch_uid,
    z.game_pk,
    z.season,
    z.game_month,
    z.catcher_id,
    l.catcher_name,
    z.pitcher_id,
    z.batter_id,
    z.pitcher_hand,
    z.batter_stand,
    z.pitch_type,
    z.release_speed,
    z.plate_x,
    z.plate_z,
    z.sz_top,
    z.sz_bot,
    z.zone_reference_plane,
    z.norm_x,
    z.norm_z,
    z.signed_edge_distance_in,
    z.is_shadow_zone,
    z.is_geometric_strike,
    z.is_called_strike,
    z.delta_run_exp,
    r.balls,
    r.strikes,
    r.outs_when_up,
    r.is_on_1b,
    r.is_on_2b,
    r.is_on_3b,
    r.call_flip_run_swing,
    r.abs_breakeven_overturn_prob,
    s.pitcher_role,
    s.pitcher_avg_velo,
    s.pitcher_vert_break_sd,
    s.pitcher_breaking_offspeed_rate,
    s.pitcher_dirt_ball_rate,
    l.knee_down_pct
FROM {{ ref('int_zone_geometry_normalized') }} z
INNER JOIN {{ ref('int_re288_leverage') }} r
    ON z.pitch_uid = r.pitch_uid
LEFT JOIN {{ ref('int_staff_volatility') }} s
    ON z.pitch_uid = s.pitch_uid
LEFT JOIN {{ ref('stg_catcher_leaderboards') }} l
    ON z.catcher_id = l.catcher_id
   AND z.season = l.season
WHERE z.is_called_take = TRUE
  AND z.is_called_strike IS NOT NULL
