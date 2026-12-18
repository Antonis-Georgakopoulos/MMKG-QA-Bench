-- point_questions_00249: "A photograph shows a street lined with white multi-storey bu... Who is the sibling of the person born in the place depicted?"
-- Golden answer: James Fox. Pipeline: SQL pre-filter -> llm_filter (rough match) -> llm_first (single best image).
WITH
born_in AS (                               -- person -> place of birth (the image shows the place, the tail)
    SELECT head AS person, tail AS place
    FROM entity_triples
    WHERE relation = '/people/person/place_of_birth'
),
siblings AS (                              -- person -> sibling
    SELECT head AS person, tail AS sibling
    FROM entity_triples
    WHERE relation = '/people/person/sibling_s./people/sibling_relationship/sibling'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: follow the whole chain first, so only
    FROM images i                           -- birthplaces of people who have a sibling are kept
    JOIN born_in b  ON b.place = i.entity   -- (all birthplaces would be ~15x more images)
    JOIN siblings s ON s.person = b.person
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A photograph shows a street lined with white multi-storey buildings, dark parked cars in the foreground, black streetlamps and iron railings, and a large leafy tree on the right. Who is the sibling of the person born in the place depicted?"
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
        {'prompt': 'Question: "A photograph shows a street lined with white multi-storey buildings, dark parked cars in the foreground, black streetlamps and iron railings, and a large leafy tree on the right. Who is the sibling of the person born in the place depicted?"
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
SELECT DISTINCT sib.name AS sibling             -- only the value the question asks for
FROM matched m
JOIN born_in b    ON b.place = m.entity
JOIN siblings s   ON s.person = b.person
JOIN entities sib ON sib.uri = s.sibling;
