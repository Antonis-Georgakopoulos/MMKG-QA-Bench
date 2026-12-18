-- point_questions_00242: "A campus photograph shows a paved plaza beside a low, flat-roofed buil ..."
-- Full question is in the Flock prompts below. Golden answer: San_Luis_Obispo,_California.
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image).
WITH city_of AS (                           -- institution -> city
    SELECT t.head, t.tail FROM entity_triples t JOIN relations r ON r.uri = t.relation WHERE r.name = 'city'
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of entities located in a city
    SELECT DISTINCT i.entity, i.path
    FROM images i
    WHERE i.entity IN (SELECT head FROM city_of)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A campus photograph shows a paved plaza beside a low, flat-roofed building with broad entrance steps on the right, a bright green lane crossing the foreground, bicycles parked in racks, and people walking near leafy trees. In which city is the university depicted in this photograph located?"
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
        {'prompt': 'Question: "A campus photograph shows a paved plaza beside a low, flat-roofed building with broad entrance steps on the right, a bright green lane crossing the foreground, bicycles parked in racks, and people walking near leafy trees. In which city is the university depicted in this photograph located?"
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
SELECT DISTINCT ce.name AS city   -- only the value the question asks for
FROM matched m
JOIN city_of c   ON c.head = m.entity
JOIN entities ce ON ce.uri = c.tail;
