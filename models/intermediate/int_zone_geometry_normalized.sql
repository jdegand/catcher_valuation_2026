WITH pitches AS (
    SELECT
        pitch_uid,
        game_pk,
        season,
        game_month,
        catcher_id,
        pitcher_id,
        batter_id,
        pitcher_hand,
        batter_stand,
        pitch_type,
        release_speed,
        plate_x,
        plate_z,
        sz_top,
        sz_bot,
        zone_reference_plane,
        is_called_take,
        is_called_strike,
        is_blocked_ball,
        delta_run_exp
    FROM {{ ref('stg_statcast_pitches') }}
    WHERE plate_x IS NOT NULL
      AND plate_z IS NOT NULL
      AND sz_top IS NOT NULL
      AND sz_bot IS NOT NULL
      AND sz_top > sz_bot
),

normalized AS (
    SELECT
        *,
        -- Standard MLB plate half-width (8.5 in) + baseball radius (1.45 in) = 9.95 in (0.829 ft)
        0.829 AS plate_half_width_ft,
        (sz_top + sz_bot) / 2.0 AS sz_mid_z,
        (sz_top - sz_bot) / 2.0 AS sz_half_height_ft,

        -- Normalize vertical location into zone-relative standard units (-1 = bottom edge, +1 = top edge)
        (plate_z - ((sz_top + sz_bot) / 2.0)) / NULLIF((sz_top - sz_bot) / 2.0, 0) AS norm_z,
        plate_x / 0.829 AS norm_x,

        -- Signed distance in inches from nearest strike-zone edge (negative = inside zone, positive = outside)
        GREATEST(
            ABS(plate_x) - 0.829,
            plate_z - sz_top,
            sz_bot - plate_z
        ) * 12.0 AS signed_edge_distance_in
    FROM pitches
)

SELECT
    pitch_uid,
    game_pk,
    season,
    game_month,
    catcher_id,
    pitcher_id,
    batter_id,
    pitcher_hand,
    batter_stand,
    pitch_type,
    release_speed,
    plate_x,
    plate_z,
    sz_top,
    sz_bot,
    zone_reference_plane,
    norm_x,
    norm_z,
    signed_edge_distance_in,
    -- Shadow zone: within +/- 2.5 inches of any strike-zone border
    CASE
        WHEN ABS(signed_edge_distance_in) <= 2.5 THEN TRUE
        ELSE FALSE
    END AS is_shadow_zone,
    CASE
        WHEN signed_edge_distance_in <= 0.0 THEN TRUE
        ELSE FALSE
    END AS is_geometric_strike,
    is_called_take,
    is_called_strike,
    is_blocked_ball,
    delta_run_exp
FROM normalized
