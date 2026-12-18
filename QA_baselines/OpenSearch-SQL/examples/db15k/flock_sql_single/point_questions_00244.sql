-- point_questions_00244: "The photograph shows a curving street lined with red-brick buildings,  ..."
-- Full question is in the Flock prompts below. Golden answer: Greenwich_Mean_Time.
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image).
WITH time_zone_of AS (                      -- place -> time zone
    SELECT t.head, t.tail FROM entity_triples t JOIN relations r ON r.uri = t.relation WHERE r.name = 'timeZone'
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of places that have a time zone
    SELECT DISTINCT i.entity, i.path
    FROM images i
    WHERE i.entity IN (SELECT head FROM time_zone_of)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "The photograph shows a curving street lined with red-brick buildings, with steep gables on the left, a leafy tree and parked cars near the centre, and a yellow ground-floor shopfront on the right. What time zone does the place pictured use?"
Do not answer the question. Only check the visual features the question describes: does this image match that visual description? Answer true only if it clearly matches.',
         'context_columns': [{'data': path, 'type': 'image'}]}
    ) AS is_match
    FROM candidates
),
filtered AS MATERIALIZED (                  -- first pass: images that match
    SELECT entity, path FROM scored WHERE is_match
),
picked AS MATERIALIZED (                    -- second pass: Flock picks the single best image
    SELECT llm_first(
        {'model_name': 'vision'},
        {'prompt': 'Question: "The photograph shows a curving street lined with red-brick buildings, with steep gables on the left, a leafy tree and parked cars near the centre, and a yellow ground-floor shopfront on the right. What time zone does the place pictured use?"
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
SELECT DISTINCT tze.name AS time_zone   -- only the value the question asks for
FROM matched m
JOIN time_zone_of tz ON tz.head = m.entity
JOIN entities tze ON tze.uri = tz.tail;
