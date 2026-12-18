-- filtering_questions_00205: "A close-up portrait shows a smiling man with swept, reddish-... Which people this man dated were born before 1946?"
-- Golden answer: Jane Fonda. Pipeline: SQL pre-filter (incl. the condition) -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH
dated AS (                                  -- celebrity -> person they dated
    SELECT head AS celebrity, tail AS partner
    FROM entity_triples
    WHERE relation = '/base/popstra/celebrity/dated./base/popstra/dated/participant'
),
born AS (                                   -- person -> birth year (dates are fractional years)
    SELECT entity AS person, value_num AS birth_year
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/people.person.date_of_birth'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: people who dated someone born before 1946
    FROM images i
    JOIN dated d ON d.celebrity = i.entity
    JOIN born b  ON b.person = d.partner
    WHERE floor(b.birth_year) < 1946
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A close-up portrait shows a smiling man with swept, reddish-blond hair wearing a black suit, white shirt, and black tie against a dark blue backdrop. Which people this man dated were born before 1946?"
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
        {'prompt': 'Question: "A close-up portrait shows a smiling man with swept, reddish-blond hair wearing a black suit, white shirt, and black tie against a dark blue backdrop. Which people this man dated were born before 1946?"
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
SELECT DISTINCT p.name AS person            -- the filtering condition is plain SQL: born before 1946
FROM matched m
JOIN dated d    ON d.celebrity = m.entity
JOIN born b     ON b.person = d.partner
JOIN entities p ON p.uri = d.partner
WHERE floor(b.birth_year) < 1946;
