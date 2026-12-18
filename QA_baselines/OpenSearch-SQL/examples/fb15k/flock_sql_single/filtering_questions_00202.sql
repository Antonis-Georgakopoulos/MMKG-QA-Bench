-- filtering_questions_00202: "A cream-coloured film poster shows a large blue rectangle ab... Which award ceremonies that presented awards honoring the film represented by this poster started in 2008?"
-- Golden answer: 60th Primetime Emmy Awards. Pipeline: SQL pre-filter (incl. the condition) -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH
honored AS (                                -- award ceremony -> film it presented an award for
    SELECT head AS ceremony, tail AS film
    FROM entity_triples
    WHERE relation = '/award/award_ceremony/awards_presented./award/award_honor/honored_for'
),
started AS (                                -- ceremony -> start year (dates are fractional years)
    SELECT entity AS ceremony, value_num AS start_year
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/time.event.start_date'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: films honored at a ceremony that started in 2008
    FROM images i
    JOIN honored h ON h.film = i.entity
    JOIN started s ON s.ceremony = h.ceremony
    WHERE floor(s.start_year) = 2008
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A cream-coloured film poster shows a large blue rectangle above a tilted grey flap with a small dark circular mark, with a row of portrait headshots against red and blue backgrounds near the bottom. Which award ceremonies that presented awards honoring the film represented by this poster started in 2008?"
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
        {'prompt': 'Question: "A cream-coloured film poster shows a large blue rectangle above a tilted grey flap with a small dark circular mark, with a row of portrait headshots against red and blue backgrounds near the bottom. Which award ceremonies that presented awards honoring the film represented by this poster started in 2008?"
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
SELECT DISTINCT c.name AS award_ceremony    -- the filtering condition is plain SQL: started in 2008
FROM matched m
JOIN honored h  ON h.film = m.entity
JOIN started s  ON s.ceremony = h.ceremony
JOIN entities c ON c.uri = h.ceremony
WHERE floor(s.start_year) = 2008;
