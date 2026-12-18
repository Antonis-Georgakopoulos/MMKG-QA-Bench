-- point_questions_00241: "An image associated with a film shows a dark-haired man wearing glasse ..."
-- Full question is in the Flock prompts below. Golden answer: 1969-08-01.
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image).
WITH director_of AS (                       -- film -> director
    SELECT t.head, t.tail FROM entity_triples t JOIN relations r ON r.uri = t.relation WHERE r.name = 'director'
),
starring AS (                               -- "film": works with a cast
    SELECT t.head, t.tail FROM entity_triples t JOIN relations r ON r.uri = t.relation WHERE r.name = 'starring'
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of films whose director has a birth date
    SELECT DISTINCT i.entity, i.path
    FROM images i
    JOIN director_of d ON d.head = i.entity
    JOIN numerical_triples n ON n.entity = d.tail AND n.attribute = 'http://dbpedia.org/ontology/birthDate'
    WHERE i.entity IN (SELECT head FROM starring)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "An image associated with a film shows a dark-haired man wearing glasses and a black cape over a gray button-front shirt, with his mouth open and a long gray object held diagonally in front of him beside a metal railing. What is the birth date of the film''s director?"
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
        {'prompt': 'Question: "An image associated with a film shows a dark-haired man wearing glasses and a black cape over a gray button-front shirt, with his mouth open and a long gray object held diagonally in front of him beside a metal railing. What is the birth date of the film''s director?"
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
SELECT DISTINCT n.value_date AS birth_date   -- only the value the question asks for
FROM matched m
JOIN director_of d ON d.head = m.entity
JOIN numerical_triples n ON n.entity = d.tail AND n.attribute = 'http://dbpedia.org/ontology/birthDate';
