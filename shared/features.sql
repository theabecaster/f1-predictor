-- Feature engineering for one target race, parameterized by :season and :round.
-- Returns one row per entered driver. Executed verbatim by BOTH the Python
-- training pipeline (pandas/sqlite3) and the Rust app (rusqlite) against the
-- same data/f1.db. model/features.json records a SHA-256 of this file; change
-- this file -> retrain and re-export, or the app refuses to predict.
--
-- Leakage rule: every feature may only read data from STRICTLY BEFORE the
-- target race, except the target race's own qualifying/grid (known pre-race).
--
-- Output columns (display columns first, then features in contract order):
--   driver_id, code, full_name, constructor_id, constructor_name,
--   actual_finish (NULL for races not yet run),
--   grid_position, avg_finish_last5, constructor_points_share, championship_position

WITH target AS (
    SELECT race_id, season, round, race_date
    FROM races
    WHERE season = :season AND round = :round
),

-- Entry list: race lineup if the race happened, else qualifying lineup,
-- else the lineup of the season's most recent completed race.
direct_entry AS (
    SELECT driver_id FROM results
    WHERE race_id = (SELECT race_id FROM target)
    UNION
    SELECT driver_id FROM qualifying
    WHERE race_id = (SELECT race_id FROM target)
),
fallback_entry AS (
    SELECT res.driver_id
    FROM results res
    WHERE res.race_id = (
        SELECT r.race_id FROM races r
        JOIN results x ON x.race_id = r.race_id
        WHERE r.season = (SELECT season FROM target)
          AND r.race_date < (SELECT race_date FROM target)
        GROUP BY r.race_id
        ORDER BY r.race_date DESC
        LIMIT 1
    )
),
entry AS (
    SELECT driver_id FROM direct_entry
    UNION
    SELECT driver_id FROM fallback_entry
    WHERE NOT EXISTS (SELECT 1 FROM direct_entry)
),

-- Season points accumulated strictly before the target round (race + sprint).
season_driver_pts AS (
    SELECT res.driver_id, SUM(res.points) AS pts
    FROM results res
    JOIN races r ON r.race_id = res.race_id
    WHERE r.season = (SELECT season FROM target)
      AND r.round < (SELECT round FROM target)
    GROUP BY res.driver_id
),
season_sprint_pts AS (
    SELECT sp.driver_id, SUM(sp.points) AS pts
    FROM sprint_results sp
    JOIN races r ON r.race_id = sp.race_id
    WHERE r.season = (SELECT season FROM target)
      AND r.round < (SELECT round FROM target)
    GROUP BY sp.driver_id
),
driver_total_pts AS (
    SELECT
        d.driver_id,
        COALESCE(sd.pts, 0) + COALESCE(ss.pts, 0) AS pts
    FROM (SELECT driver_id FROM season_driver_pts
          UNION SELECT driver_id FROM season_sprint_pts) d
    LEFT JOIN season_driver_pts sd ON sd.driver_id = d.driver_id
    LEFT JOIN season_sprint_pts ss ON ss.driver_id = d.driver_id
),
championship AS (
    SELECT driver_id, RANK() OVER (ORDER BY pts DESC) AS champ_pos
    FROM driver_total_pts
),

-- Each entered driver's current constructor: most recent race on or before
-- the target date (includes the target race itself once it has results).
driver_constructor AS (
    SELECT
        e.driver_id,
        (SELECT res.constructor_id
         FROM results res
         JOIN races r ON r.race_id = res.race_id
         WHERE res.driver_id = e.driver_id
           AND r.race_date <= (SELECT race_date FROM target)
         ORDER BY r.race_date DESC
         LIMIT 1) AS constructor_id
    FROM entry e
),
constructor_pts AS (
    SELECT res.constructor_id, SUM(res.points) AS pts
    FROM results res
    JOIN races r ON r.race_id = res.race_id
    WHERE r.season = (SELECT season FROM target)
      AND r.round < (SELECT round FROM target)
    GROUP BY res.constructor_id
),
total_pts AS (
    SELECT SUM(pts) AS total FROM constructor_pts
)

SELECT
    e.driver_id                                            AS driver_id,
    d.code                                                 AS code,
    d.given_name || ' ' || d.family_name                   AS full_name,
    dc.constructor_id                                      AS constructor_id,
    c.name                                                 AS constructor_name,
    tres.position_order                                    AS actual_finish,

    -- feature: grid_position (race grid if known; else quali position; 0=pit lane -> 20)
    CAST(COALESCE(NULLIF(tres.grid, 0), q.position, 20) AS REAL) AS grid_position,

    -- feature: avg_finish_last5 (across seasons, strictly before target date)
    (SELECT AVG(pos) FROM (
        SELECT res.position_order AS pos
        FROM results res
        JOIN races r ON r.race_id = res.race_id
        WHERE res.driver_id = e.driver_id
          AND r.race_date < (SELECT race_date FROM target)
        ORDER BY r.race_date DESC
        LIMIT 5
    ))                                                     AS avg_finish_last5,

    -- feature: constructor_points_share (0..1 of all constructor points this season so far)
    CASE
        WHEN (SELECT total FROM total_pts) > 0
        THEN COALESCE(cp.pts, 0) * 1.0 / (SELECT total FROM total_pts)
        ELSE NULL
    END                                                    AS constructor_points_share,

    -- feature: championship_position (rank by season points before this round)
    CAST(ch.champ_pos AS REAL)                             AS championship_position

FROM entry e
JOIN drivers d              ON d.driver_id = e.driver_id
LEFT JOIN driver_constructor dc ON dc.driver_id = e.driver_id
LEFT JOIN constructors c    ON c.constructor_id = dc.constructor_id
LEFT JOIN results tres      ON tres.race_id = (SELECT race_id FROM target)
                           AND tres.driver_id = e.driver_id
LEFT JOIN qualifying q      ON q.race_id = (SELECT race_id FROM target)
                           AND q.driver_id = e.driver_id
LEFT JOIN championship ch   ON ch.driver_id = e.driver_id
LEFT JOIN constructor_pts cp ON cp.constructor_id = dc.constructor_id
ORDER BY grid_position;
