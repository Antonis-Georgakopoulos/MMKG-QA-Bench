-- point_questions_00243: "The photograph shows a smiling, gray-haired man wearing glasses and a  ..."
-- Full question is in the Flock prompts below. Golden answer: Andrew_Stanton.
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image).
WITH writer_of AS (                         -- film -> writer
    SELECT t.head, t.tail FROM entity_triples t JOIN relations r ON r.uri = t.relation WHERE r.name = 'writer'
),
director_of AS (                            -- film -> director
    SELECT t.head, t.tail FROM entity_triples t JOIN relations r ON r.uri = t.relation WHERE r.name = 'director'
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of people who wrote a film that has a director
    SELECT DISTINCT i.entity, i.path
    FROM images i
    JOIN writer_of w ON w.tail = i.entity
    WHERE w.head IN (SELECT head FROM director_of)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "The photograph shows a smiling, gray-haired man wearing glasses and a light checked button-up shirt, seated against a woven chair back with glass panels and white beams behind him. Who directed the film written by this man?"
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
        {'prompt': 'Question: "The photograph shows a smiling, gray-haired man wearing glasses and a light checked button-up shirt, seated against a woven chair back with glass panels and white beams behind him. Who directed the film written by this man?"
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
SELECT DISTINCT de.name AS director   -- only the value the question asks for
FROM matched m
JOIN writer_of w   ON w.tail = m.entity
JOIN director_of d ON d.head = w.head
JOIN entities de ON de.uri = d.tail;
