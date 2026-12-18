-- Q1 (point_questions_00240): "An animated scene shows a red-haired woman in a pink cardigan ... What is the birth date of this show's composer?"
-- Golden answer: 1952-12-19. Pipeline: SQL pre-filter -> llm_filter (rough match) -> llm_first (single best image).
WITH composer_of AS (                       -- work -> composer
    SELECT t.head AS work, t.tail AS composer
    FROM entity_triples t JOIN relations r ON r.uri = t.relation
    WHERE r.name IN ('composer', 'musicComposer')
),
tv_shows AS (                               -- "show": works aired on a TV network
    SELECT DISTINCT t.head AS work
    FROM entity_triples t JOIN relations r ON r.uri = t.relation
    WHERE r.name = 'network'
),
candidates AS MATERIALIZED (                -- cheap SQL filtering before any vision call
    SELECT DISTINCT i.entity, i.path
    FROM images i
    JOIN composer_of co ON co.work = i.entity
    JOIN tv_shows s     ON s.work  = i.entity
    JOIN numerical_triples n ON n.entity = co.composer
                            AND n.attribute = 'http://dbpedia.org/ontology/birthDate'
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "An animated scene shows a red-haired woman in a pink cardigan on the left and a dark-skinned woman with short black hair and a white top leaning toward her with outstretched arms, beside a window framed by red curtains. What is the birth date of this show''s composer?"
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
        {'prompt': 'Question: "An animated scene shows a red-haired woman in a pink cardigan on the left and a dark-skinned woman with short black hair and a white top leaning toward her with outstretched arms, beside a window framed by red curtains. What is the birth date of this show''s composer?"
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
JOIN composer_of co ON co.work = m.entity
JOIN numerical_triples n ON n.entity = co.composer
                        AND n.attribute = 'http://dbpedia.org/ontology/birthDate';
