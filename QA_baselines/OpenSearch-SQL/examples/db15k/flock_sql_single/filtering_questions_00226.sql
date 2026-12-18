-- filtering_questions_00226: "A side-by-side image shows a grey-haired man wearing glasses ..."
-- Full question is in the Flock prompts below. Golden answer: Hamlet_(1990_film).
-- Pipeline: SQL pre-filter -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH writer_of AS (                         -- film -> writer
    SELECT t.head AS film, t.tail AS writer
    FROM entity_triples t JOIN relations r ON r.uri = t.relation
    WHERE r.name = 'writer'
),
release AS (                                -- film -> release date
    SELECT entity AS film, value_date
    FROM numerical_triples
    WHERE attribute = 'http://dbpedia.org/ontology/releaseDate' AND value_date IS NOT NULL
),
candidates AS MATERIALIZED (                -- cheap SQL filtering: images of people who wrote a film with a release date
    SELECT DISTINCT i.entity, i.path
    FROM images i
    JOIN writer_of w ON w.writer = i.entity
    WHERE w.film IN (SELECT film FROM release)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A side-by-side image shows a grey-haired man wearing glasses with a black retaining cord, a light-coloured jacket with dark green patterned trim, and a blue striped shirt on the left, beside a brown-toned drawing of a long-haired, bearded face on the right. Which films written by the photographed man were released after 1980?"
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
        {'prompt': 'Question: "A side-by-side image shows a grey-haired man wearing glasses with a black retaining cord, a light-coloured jacket with dark green patterned trim, and a blue striped shirt on the left, beside a brown-toned drawing of a long-haired, bearded face on the right. Which films written by the photographed man were released after 1980?"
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
SELECT DISTINCT fe.name AS film            -- the filtering condition is plain SQL: released after 1980
FROM matched m
JOIN writer_of w ON w.writer = m.entity
JOIN release rd  ON rd.film = w.film
JOIN entities fe ON fe.uri = w.film
WHERE year(rd.value_date) > 1980;
