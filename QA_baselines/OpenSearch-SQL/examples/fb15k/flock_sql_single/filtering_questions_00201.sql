-- filtering_questions_00201: "A film poster shows two men in suits suspended in midair wit... Which people making personal appearances in this film were born before 1970?"
-- Golden answer: Brooke Shields. Pipeline: SQL pre-filter (incl. the condition) -> llm_filter (match) -> llm_first (single best image) -> SQL condition.
WITH
appears_in AS (                             -- film -> person making a personal appearance in it
    SELECT head AS film, tail AS person
    FROM entity_triples
    WHERE relation = '/film/film/personal_appearances./film/personal_film_appearance/person'
),
born AS (                                   -- person -> birth year (dates are fractional years)
    SELECT entity AS person, value_num AS birth_year
    FROM numerical_triples
    WHERE attribute = 'http://rdf.freebase.com/ns/people.person.date_of_birth'
),
candidates AS MATERIALIZED (
    SELECT DISTINCT i.entity, i.path        -- cheap SQL filtering: films with an appearing person born before 1970
    FROM images i
    JOIN appears_in a ON a.film = i.entity
    JOIN born b       ON b.person = a.person
    WHERE floor(b.birth_year) < 1970
),
scored AS MATERIALIZED (                    -- visual identification outsourced to Flock,
    SELECT entity, path, llm_filter(         -- computed as a column so it runs only on the candidates
        {'model_name': 'vision'},
        {'prompt': 'Question: "A film poster shows two men in suits suspended in midair with bent legs and handguns against a cloudy grey background; the man higher on the left wears glasses and has an open mouth, while the dark-haired man lower on the right wears a black jacket. Which people making personal appearances in this film were born before 1970?"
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
        {'prompt': 'Question: "A film poster shows two men in suits suspended in midair with bent legs and handguns against a cloudy grey background; the man higher on the left wears glasses and has an open mouth, while the dark-haired man lower on the right wears a black jacket. Which people making personal appearances in this film were born before 1970?"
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
SELECT DISTINCT p.name AS person            -- the filtering condition is plain SQL: born before 1970
FROM matched m
JOIN appears_in a ON a.film = m.entity
JOIN born b       ON b.person = a.person
JOIN entities p   ON p.uri = a.person
WHERE floor(b.birth_year) < 1970;
