-- point_questions_00244: "The map shows a county divided into muted green, pink, and b... What time zone does the county represented by this map use?"
-- Golden answer: Pacific Time Zone. Pipeline: SQL pre-filter -> llm_filter (rough match) -> llm_first (single best image).
WITH
time_zone_of AS (                          -- place -> time zone it uses
    SELECT head AS place, tail AS time_zone
    FROM entity_triples
    WHERE relation = '/location/location/time_zones'
),
counties AS (                              -- the question says the map is a county: keep only counties
    SELECT head AS county FROM entity_triples WHERE relation = '/location/us_county/county_seat'
    UNION SELECT tail FROM entity_triples WHERE relation = '/location/hud_county_place/county'
    UNION SELECT uri FROM entities WHERE name LIKE '% County%'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: images of counties that have a time zone
    FROM images i                           -- (all places with a time zone would be ~3.5x more images)
    JOIN time_zone_of t ON t.place = i.entity
    JOIN counties c     ON c.county = i.entity
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "The map shows a county divided into muted green, pink, and brown areas, with blue waterways, pale yellow surroundings, a legend at the lower left, and a gray inset map with a red highlighted patch at the lower right. What time zone does the county represented by this map use?"
Do not answer the question. Only check the visual features the question describes: does this image match that visual description? Answer true only if it clearly matches.',
         'context_columns': [{'data': path, 'type': 'image'}]}
    ) AS is_match
    FROM candidates
),
filtered AS MATERIALIZED (                  -- first pass: images that roughly match
    SELECT entity, path FROM scored WHERE is_match
),
picked AS MATERIALIZED (                    -- second pass: Flock picks the single best image
    SELECT llm_first(
        {'model_name': 'vision'},
        {'prompt': 'Question: "The map shows a county divided into muted green, pink, and brown areas, with blue waterways, pale yellow surroundings, a legend at the lower left, and a gray inset map with a red highlighted patch at the lower right. What time zone does the county represented by this map use?"
Do not answer the question. Select the image that is most closely related to the visual description in the question, considering only the visual features it describes.',
         'context_columns': [{'data': path, 'name': 'path', 'type': 'image'}]}
    ) AS pick
    FROM filtered
),
matched AS (
    SELECT f.entity, f.path
    FROM filtered f, picked p
    -- llm_first returns the chosen row's context columns as JSON:
    -- [{"data": ["<path>"], "name": "path", "type": "image"}]
    WHERE f.path = p.pick ->> '$[0].data[0]'
)
SELECT DISTINCT z.name AS time_zone           -- only the value the question asks for
FROM matched m
JOIN time_zone_of t ON t.place = m.entity
JOIN entities z     ON z.uri = t.time_zone;
