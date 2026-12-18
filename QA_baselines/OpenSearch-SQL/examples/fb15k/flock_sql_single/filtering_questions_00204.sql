-- filtering_questions_00204: "A close-up portrait shows a man with short grey hair, a grey... Which films executive produced by this man were initially released after 1980?"
-- Golden answer: Octopussy, For Your Eyes Only (film). Pipeline: SQL pre-filter (incl. the condition) -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH
exec_produced AS (                          -- film -> its executive producer
    SELECT head AS film, tail AS producer
    FROM entity_triples
    WHERE relation = '/film/film/executive_produced_by'
),
released AS (                               -- film -> initial release year (fractional years)
    SELECT entity AS film, value_num AS release_year
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/film.film.initial_release_date'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: executive producers of a film released after 1980
    FROM images i
    JOIN exec_produced x ON x.producer = i.entity
    JOIN released r      ON r.film = x.film
    WHERE floor(r.release_year) > 1980
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A close-up portrait shows a man with short grey hair, a grey beard and moustache, and large gold-coloured glasses, wearing a black tuxedo jacket, white shirt, and black bow tie against a dark background. Which films executive produced by this man were initially released after 1980?"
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
        {'prompt': 'Question: "A close-up portrait shows a man with short grey hair, a grey beard and moustache, and large gold-coloured glasses, wearing a black tuxedo jacket, white shirt, and black bow tie against a dark background. Which films executive produced by this man were initially released after 1980?"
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
SELECT DISTINCT f.name AS film              -- the filtering condition is plain SQL: released after 1980
FROM matched m
JOIN exec_produced x ON x.producer = m.entity
JOIN released r      ON r.film = x.film
JOIN entities f      ON f.uri = x.film
WHERE floor(r.release_year) > 1980;
