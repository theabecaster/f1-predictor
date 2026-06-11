-- Feature engineering for one target race, parameterized by :season and :round.
-- Returns one row per entered driver. Executed verbatim by BOTH the Python
-- training pipeline (pandas/sqlite3) and the Rust app (rusqlite) against the
-- same data/f1.db. The model contracts in model/*.features.json record a
-- SHA-256 of this file; change this file -> retrain and re-export.
--
-- TWO MODELS share this query:
--   race model     uses all features (grid + quali columns included)
--   pre-quali model uses only columns knowable before Saturday qualifying
-- Each contract lists its own feature subset BY NAME; unused columns are ignored.
--
-- Leakage rule: every feature may only read data from STRICTLY BEFORE the
-- target race, except the target race's own qualifying/grid (known pre-race,
-- used only by the race model).
--
-- v2 features (research-backed, see README):
--   grid_position            race model only; quali order incl. penalties
--   quali_gap_pct            race model only; best-lap % gap to session best
--   avg_finish_last5         rolling driver form (cross-season)
--   avg_finish_last3         shorter form window, recency emphasis
--   constructor_form_last3   constructor avg points/race over its last 3 races
--   constructor_points_share season-long constructor strength (0..1)
--   track_avg_finish         driver's avg finish at this circuit, last 4 years
--   dnf_rate_last10          driver mechanical/incident retirement rate
--   teammate_quali_delta     avg (driver - teammate) quali position, last 3 quali
--   championship_position    rank by season points before this round

WITH target AS (
    SELECT race_id, season, round, race_date, circuit_id
    FROM races
    WHERE season = :season AND round = :round
),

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
),

-- Constructor rolling form: avg points per race over the constructor's last
-- 3 race events before the target date (sum of both cars per event).
constructor_form AS (
    SELECT
        dc.driver_id,
        (SELECT AVG(ev_pts) FROM (
            SELECT SUM(res.points) AS ev_pts
            FROM results res
            JOIN races r ON r.race_id = res.race_id
            WHERE res.constructor_id = dc.constructor_id
              AND r.race_date < (SELECT race_date FROM target)
            GROUP BY r.race_id
            ORDER BY MAX(r.race_date) DESC
            LIMIT 3
        )) AS form_pts
    FROM driver_constructor dc
),

-- Target-race qualifying with best lap (ms) across Q1/Q2/Q3 per driver.
target_quali AS (
    SELECT
        q.driver_id,
        q.position,
        MIN(COALESCE(q.q3_ms, 999999999),
            COALESCE(q.q2_ms, 999999999),
            COALESCE(q.q1_ms, 999999999)) AS best_ms
    FROM qualifying q
    WHERE q.race_id = (SELECT race_id FROM target)
),
quali_best AS (
    SELECT MIN(best_ms) AS session_best
    FROM target_quali
    WHERE best_ms < 999999999
),

-- Teammate quali delta: driver position minus teammate position, averaged
-- over the constructor's last 3 qualifying sessions before the target.
teammate_delta AS (
    SELECT
        e.driver_id,
        (SELECT AVG(q1.position - q2.position)
         FROM qualifying q1
         JOIN races r ON r.race_id = q1.race_id
         JOIN results res1 ON res1.race_id = q1.race_id AND res1.driver_id = q1.driver_id
         JOIN results res2 ON res2.race_id = q1.race_id
                          AND res2.constructor_id = res1.constructor_id
                          AND res2.driver_id != q1.driver_id
         JOIN qualifying q2 ON q2.race_id = q1.race_id AND q2.driver_id = res2.driver_id
         WHERE q1.driver_id = e.driver_id
           AND r.race_date < (SELECT race_date FROM target)
           AND q1.race_id IN (
               SELECT q3.race_id FROM qualifying q3
               JOIN races r3 ON r3.race_id = q3.race_id
               WHERE q3.driver_id = e.driver_id
                 AND r3.race_date < (SELECT race_date FROM target)
               ORDER BY r3.race_date DESC
               LIMIT 3
           )) AS delta
    FROM entry e
)

SELECT
    e.driver_id                                            AS driver_id,
    d.code                                                 AS code,
    d.given_name || ' ' || d.family_name                   AS full_name,
    dc.constructor_id                                      AS constructor_id,
    c.name                                                 AS constructor_name,
    tres.position_order                                    AS actual_finish,

    -- feature (race model): grid position; pit-lane start (0) -> back of grid
    CAST(COALESCE(NULLIF(tres.grid, 0), tq.position) AS REAL) AS grid_position,

    -- feature (race model): best quali lap % gap to session best (0 = pole pace)
    CASE
        WHEN tq.best_ms < 999999999 AND (SELECT session_best FROM quali_best) IS NOT NULL
        THEN (tq.best_ms - (SELECT session_best FROM quali_best)) * 100.0
             / (SELECT session_best FROM quali_best)
        ELSE NULL
    END                                                    AS quali_gap_pct,

    -- feature: rolling driver form, last 5 races (cross-season)
    (SELECT AVG(pos) FROM (
        SELECT res.position_order AS pos
        FROM results res
        JOIN races r ON r.race_id = res.race_id
        WHERE res.driver_id = e.driver_id
          AND r.race_date < (SELECT race_date FROM target)
        ORDER BY r.race_date DESC
        LIMIT 5
    ))                                                     AS avg_finish_last5,

    -- feature: rolling driver form, last 3 races (recency emphasis)
    (SELECT AVG(pos) FROM (
        SELECT res.position_order AS pos
        FROM results res
        JOIN races r ON r.race_id = res.race_id
        WHERE res.driver_id = e.driver_id
          AND r.race_date < (SELECT race_date FROM target)
        ORDER BY r.race_date DESC
        LIMIT 3
    ))                                                     AS avg_finish_last3,

    -- feature: constructor rolling form (avg team points per event, last 3)
    cf.form_pts                                            AS constructor_form_last3,

    -- feature: constructor season points share (0..1)
    CASE
        WHEN (SELECT total FROM total_pts) > 0
        THEN COALESCE(cp.pts, 0) * 1.0 / (SELECT total FROM total_pts)
        ELSE NULL
    END                                                    AS constructor_points_share,

    -- feature: driver avg finish at this circuit, last 4 years
    (SELECT AVG(res.position_order)
     FROM results res
     JOIN races r ON r.race_id = res.race_id
     WHERE res.driver_id = e.driver_id
       AND r.circuit_id = (SELECT circuit_id FROM target)
       AND r.race_date < (SELECT race_date FROM target)
       AND r.race_date >= date((SELECT race_date FROM target), '-4 years')
    )                                                      AS track_avg_finish,

    -- feature: driver DNF rate over last 10 races (not classified = DNF)
    (SELECT AVG(CASE WHEN dnf.position IS NULL THEN 1.0 ELSE 0.0 END) FROM (
        SELECT res.position
        FROM results res
        JOIN races r ON r.race_id = res.race_id
        WHERE res.driver_id = e.driver_id
          AND r.race_date < (SELECT race_date FROM target)
        ORDER BY r.race_date DESC
        LIMIT 10
    ) dnf)                                                 AS dnf_rate_last10,

    -- feature: avg quali position delta vs teammate, last 3 sessions
    td.delta                                               AS teammate_quali_delta,

    -- feature: rank by season points before this round
    CAST(ch.champ_pos AS REAL)                             AS championship_position

FROM entry e
JOIN drivers d              ON d.driver_id = e.driver_id
LEFT JOIN driver_constructor dc ON dc.driver_id = e.driver_id
LEFT JOIN constructors c    ON c.constructor_id = dc.constructor_id
LEFT JOIN results tres      ON tres.race_id = (SELECT race_id FROM target)
                           AND tres.driver_id = e.driver_id
LEFT JOIN target_quali tq   ON tq.driver_id = e.driver_id
LEFT JOIN championship ch   ON ch.driver_id = e.driver_id
LEFT JOIN constructor_pts cp ON cp.constructor_id = dc.constructor_id
LEFT JOIN constructor_form cf ON cf.driver_id = e.driver_id
LEFT JOIN teammate_delta td ON td.driver_id = e.driver_id
ORDER BY COALESCE(grid_position, championship_position, 99), driver_id;
