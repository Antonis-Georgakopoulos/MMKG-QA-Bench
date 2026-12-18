-- filtering_questions_00203: "A black-and-white portrait shows a woman with short, dark, w... Which award categories for which this woman was nominated were established before 1955?"
-- Golden answer: Academy Award for Best Actress, Primetime Emmy Award for Outstanding Lead Actress in a Comedy Series. Pipeline: SQL pre-filter (incl. the condition) -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH
nominated_for AS (                          -- person -> award category they were nominated for
    SELECT head AS person, tail AS award
    FROM entity_triples
    WHERE relation = '/award/award_nominee/award_nominations./award/award_nomination/award'
),
established AS (                            -- award category -> year established (fractional years)
    SELECT entity AS award, value_num AS established_year
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/award.award_category.date_established'
),
women AS (                                  -- "this woman": the female gender entity is named 'female organism'
    SELECT g.head AS person
    FROM entity_triples g JOIN entities ge ON ge.uri = g.tail
    WHERE g.relation = '/people/person/gender' AND ge.name = 'female organism'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: women nominated for a category established before 1955
    FROM images i
    JOIN nominated_for n ON n.person = i.entity
    JOIN established e   ON e.award = n.award
    WHERE floor(e.established_year) < 1955
      AND i.entity IN (SELECT person FROM women)
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A black-and-white portrait shows a woman with short, dark, wavy hair, looking toward the camera in a light V-neck garment and a long necklace, against a patterned backdrop. Which award categories for which this woman was nominated were established before 1955?"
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
        {'prompt': 'Question: "A black-and-white portrait shows a woman with short, dark, wavy hair, looking toward the camera in a light V-neck garment and a long necklace, against a patterned backdrop. Which award categories for which this woman was nominated were established before 1955?"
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
SELECT DISTINCT a.name AS award_category    -- the filtering condition is plain SQL: established before 1955
FROM matched m
JOIN nominated_for n ON n.person = m.entity
JOIN established e   ON e.award = n.award
JOIN entities a      ON a.uri = n.award
WHERE floor(e.established_year) < 1955;
