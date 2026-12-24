WITH raw_pitches AS (
    SELECT *
    FROM {{ source('raw', 'raw_statcast_pitches') }}
    WHERE game_pk IS NOT NULL
      AND at_bat_number IS NOT NULL
      AND pitch_number IS NOT NULL
      AND fielder_2 IS NOT NULL
      AND pitcher IS NOT NULL
      AND batter IS NOT NULL
      AND game_type = 'R'
),

cleaned AS (
    SELECT
        CAST(game_pk AS BIGINT) || '-' || CAST(at_bat_number AS INTEGER) || '-' || CAST(pitch_number AS INTEGER) AS pitch_uid,
        CAST(game_pk AS BIGINT) AS game_pk,
        CAST(game_date AS DATE) AS game_date,
        CAST(game_year AS INTEGER) AS season,
        EXTRACT(MONTH FROM CAST(game_date AS DATE)) AS game_month,
        CAST(inning AS INTEGER) AS inning,
        inning_topbot,
        CAST(at_bat_number AS INTEGER) AS at_bat_number,
        CAST(pitch_number AS INTEGER) AS pitch_number,

        -- Battery & batter IDs
        CAST(fielder_2 AS INTEGER) AS catcher_id,
        CAST(pitcher AS INTEGER) AS pitcher_id,
        CAST(batter AS INTEGER) AS batter_id,
        p_throws AS pitcher_hand,
        stand AS batter_stand,
        home_team,
        away_team,

        -- Count & base-out state
        CAST(balls AS INTEGER) AS balls,
        CAST(strikes AS INTEGER) AS strikes,
        CAST(outs_when_up AS INTEGER) AS outs_when_up,
        CASE WHEN on_1b IS NOT NULL THEN 1 ELSE 0 END AS is_on_1b,
        CASE WHEN on_2b IS NOT NULL THEN 1 ELSE 0 END AS is_on_2b,
        CASE WHEN on_3b IS NOT NULL THEN 1 ELSE 0 END AS is_on_3b,
        CAST(bat_score AS INTEGER) AS bat_score,
        CAST(fld_score AS INTEGER) AS fld_score,

        -- Pitch characteristics
        pitch_type,
        pitch_name,
        CAST(release_speed AS DOUBLE) AS release_speed,
        CAST(release_spin_rate AS DOUBLE) AS release_spin_rate,
        CAST(pfx_x AS DOUBLE) AS pfx_x,
        CAST(pfx_z AS DOUBLE) AS pfx_z,
        CAST(plate_x AS DOUBLE) AS plate_x,
        CAST(plate_z AS DOUBLE) AS plate_z,
        CAST(sz_top AS DOUBLE) AS sz_top,
        CAST(sz_bot AS DOUBLE) AS sz_bot,

        -- Rule-era strike zone coordinate plane indicator
        CASE
            WHEN CAST(game_year AS INTEGER) >= 2026 THEN 'middle_of_plate_abs'
            ELSE 'front_of_plate'
        END AS zone_reference_plane,

        -- Pitch outcome & called-take flags
        description AS pitch_description,
        events AS pa_event,
        type AS pitch_result_type,
        CASE
            WHEN description IN ('called_strike', 'ball', 'blocked_ball') THEN TRUE
            ELSE FALSE
        END AS is_called_take,
        CASE
            WHEN description = 'called_strike' THEN 1
            WHEN description IN ('ball', 'blocked_ball') THEN 0
            ELSE NULL
        END AS is_called_strike,
        CASE
            WHEN description = 'blocked_ball' THEN 1
            ELSE 0
        END AS is_blocked_ball,
        CAST(delta_run_exp AS DOUBLE) AS delta_run_exp

    FROM raw_pitches
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY game_pk, at_bat_number, pitch_number
        ORDER BY game_date DESC
    ) = 1
)

SELECT * FROM cleaned
